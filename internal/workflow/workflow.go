// Package workflow runs a transcription: the direct path for speech models,
// and for general-purpose models a first transcript followed by a review
// agent that checks and corrects it within hard budgets.
package workflow

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/agents"
	"github.com/cyanxxy/transcription-agent-go/internal/audio"
	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/export"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
	"github.com/cyanxxy/transcription-agent-go/internal/skills"
)

// ProgressFn is the callback used to push UI updates.
type ProgressFn func(stage string, fraction float64)

// Workflow holds shared state for the pipeline.
type Workflow struct {
	Deps        *config.AppDeps
	Client      *gemini.Client
	Parakeet    *agents.ParakeetSidecar // optional
	Skills      *skills.Registry        // optional skill registry
	Status      models.ProcessingStatus
	CurrentFile string

	mu sync.Mutex
}

// New builds a workflow from an API key plus options.
func New(apiKey string, opts ...config.TranscriptionOption) (*Workflow, error) {
	deps, err := config.NewAppDeps(apiKey, opts...)
	if err != nil {
		return nil, err
	}
	return &Workflow{
		Deps:   deps,
		Client: gemini.NewClient(apiKey),
		Status: models.StatusIdle,
	}, nil
}

// WithClient overrides the underlying Gemini client (useful for tests).
func (w *Workflow) WithClient(c *gemini.Client) *Workflow {
	w.Client = c
	return w
}

// WithParakeet attaches an optional sidecar.
func (w *Workflow) WithParakeet(p *agents.ParakeetSidecar) *Workflow {
	w.Parakeet = p
	return w
}

// WithSkills attaches an optional skill registry.
func (w *Workflow) WithSkills(reg *skills.Registry) *Workflow {
	w.Skills = reg
	return w
}

// activeSkills returns the registry when skills are enabled for this run, else nil.
func (w *Workflow) activeSkills(deps *config.TranscriptionDeps) *skills.Registry {
	if deps != nil && !deps.UseSkills {
		return nil
	}
	return w.Skills
}

// TranscribeInput describes a single end-to-end transcription run.
type TranscribeInput struct {
	FileBytes    []byte
	FilePath     string
	Filename     string
	CustomPrompt string
	UserContext  *models.TranscriptContext
	Progress     ProgressFn
	RunFinished  func(*models.AgentRun)
}

// RunBudgetError reports a quota-safe preflight rejection. Its fields and
// message contain only user-controlled run limits and derived token counts, so
// server front-ends may return it without exposing paths or upstream details.
type RunBudgetError struct {
	MinimumTokens int64
	CandidateRuns int
	MaximumTokens int
}

func (e *RunBudgetError) Error() string {
	if e == nil {
		return "transcription run exceeds its token budget"
	}
	return fmt.Sprintf(
		"audio requires at least %d Gemini input tokens for %d initial candidate(s), exceeding the configured agent token budget of %d; reduce the audio duration or candidate strategy, or increase agent_max_tokens",
		e.MinimumTokens,
		e.CandidateRuns,
		e.MaximumTokens,
	)
}

// Transcribe runs the full pipeline and returns the final TranscriptResult.
func (w *Workflow) Transcribe(ctx context.Context, in TranscribeInput) (*models.TranscriptResult, error) {
	if (in.FileBytes == nil) == (strings.TrimSpace(in.FilePath) == "") {
		return nil, errors.New("provide exactly one of file bytes or file path")
	}
	if in.Filename == "" {
		return nil, errors.New("filename is required")
	}
	w.setStatus(models.StatusProcessing, in.Filename)
	succeeded := false
	defer func() {
		if succeeded {
			w.setStatus(models.StatusComplete, in.Filename)
			return
		}
		w.setStatus(models.StatusError, in.Filename)
	}()

	runDeps, err := w.createRunDeps()
	if err != nil {
		return nil, fmt.Errorf("prepare run deps: %w", err)
	}
	defer func() {
		_ = os.RemoveAll(runDeps.TempDir)
	}()
	if err := agents.ValidateSpeechCredentials(runDeps); err != nil {
		return nil, err
	}

	if in.Progress != nil {
		in.Progress("Validating audio file...", 0.1)
	}
	tempPath := strings.TrimSpace(in.FilePath)
	if tempPath == "" {
		tempPath, err = writeUpload(runDeps.TempDir, in.Filename, in.FileBytes)
		if err != nil {
			w.setStatus(models.StatusError, in.Filename)
			return nil, err
		}
	} else {
		tempPath, err = stageInputPath(runDeps.TempDir, tempPath, in.Filename)
		if err != nil {
			w.setStatus(models.StatusError, in.Filename)
			return nil, err
		}
	}
	if err := audio.Validate(ctx, tempPath, in.Filename, runDeps.MaxFileSizeMB); err != nil {
		w.setStatus(models.StatusError, in.Filename)
		return nil, err
	}

	if in.Progress != nil {
		in.Progress("Processing audio...", 0.2)
	}
	probe, err := audio.ProbeFile(ctx, tempPath)
	if err != nil {
		w.setStatus(models.StatusError, in.Filename)
		return nil, err
	}
	// The container duration is an estimate for some inputs (VBR MP3 without
	// a Xing header can be off by minutes), so decode once for the exact
	// length and, for adaptive chunking, the silence map in the same pass.
	analysis, err := audio.Analyze(ctx, tempPath, runDeps.ChunkStrategy == audio.ChunkStrategyAdaptive)
	if err != nil {
		w.setStatus(models.StatusError, in.Filename)
		return nil, err
	}
	probe.DurationMS = analysis.DurationMS
	if probe.DurationMS > 34200000 {
		w.setStatus(models.StatusError, in.Filename)
		return nil, errors.New("audio exceeds Gemini's 9.5 hour per-prompt limit")
	}
	needsChunking := probe.DurationMS > runDeps.ChunkDurationMS
	chunkCount := 1
	var chunkPlan []audio.Chunk
	if needsChunking {
		chunkPlan, err = audio.PlanAdaptiveChunks(probe.DurationMS, audio.ChunkPlanOptions{
			DurationMS:   runDeps.ChunkDurationMS,
			OverlapMS:    runDeps.ChunkOverlapMS,
			Strategy:     runDeps.ChunkStrategy,
			SilenceSpans: analysis.Silences,
		})
		if err != nil {
			w.setStatus(models.StatusError, in.Filename)
			return nil, err
		}
		chunkCount = len(chunkPlan)
	}
	metadata := audio.Metadata(probe, in.Filename, needsChunking, chunkCount, runDeps.ChunkStrategy)

	reg := w.activeSkills(runDeps)
	specs := resolveCandidateSpecs(runDeps, reg)
	if err := validateCandidateSpecs(specs); err != nil {
		return nil, err
	}
	if err := validateMinimumAudioTokenBudget(probe.DurationMS, chunkCount, runDeps, specs); err != nil {
		return nil, err
	}
	recorder := newRunRecorder(runDeps, specs, chunkCount)
	recorder.start()
	ctx = withRunRecorder(ctx, recorder)
	ctx, runCancel := context.WithTimeout(ctx, time.Duration(recorder.run.Budget.MaxWallTimeSeconds)*time.Second)
	defer runCancel()
	ctx = gemini.WithInteractionObserver(ctx, recorder.observeInteraction)
	runFinalized := false
	defer func() {
		if runFinalized {
			return
		}
		status := models.AgentRunFailed
		if errors.Is(ctx.Err(), context.Canceled) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
			status = models.AgentRunCanceled
		}
		if in.RunFinished != nil {
			in.RunFinished(recorder.finish(nil, nil, nil, status))
		}
	}()

	// Optional model-driven skill router: when enabled and the user supplied no
	// explicit format, ask the model to pick a format skill from the request.
	userCtx := in.UserContext
	var skillNotes []string
	if reg != nil && runDeps.UseSkillRouter && w.Client != nil {
		cur := ""
		if userCtx != nil {
			cur = userCtx.ExpectedFormat
		}
		if strings.TrimSpace(cur) == "" {
			routerModel := runDeps.ModelName
			if config.IsDirectSpeechModel(routerModel) {
				routerModel = runDeps.JudgeModelName
			}
			router := skills.NewRouter(reg, w.Client, routerModel)
			if key, name, rerr := router.RouteFormat(ctx, routerHint(in, userCtx)); rerr == nil && key != "" {
				c := models.TranscriptContext{}
				if userCtx != nil {
					c = *userCtx
				}
				c.ExpectedFormat = key
				userCtx = &c
				skillNotes = append(skillNotes, fmt.Sprintf("Skill router selected %q (format=%s).", name, key))
			}
		}
	}

	contextPrompt := ""
	var speakerNames []string
	if userCtx != nil {
		contextPrompt = agents.BuildContextPromptWithSkills(*userCtx, reg)
		speakerNames = append(speakerNames, userCtx.SpeakerNames...)
		runDeps.LanguageCodes = append([]string(nil), userCtx.LanguageCodes...)
		vocabulary := dedupePreservingOrder(append(append([]string(nil), userCtx.TechnicalTerms...), userCtx.Keywords...))
		runDeps.CustomVocabulary = vocabulary[:min(len(vocabulary), config.MaxCustomVocabularyTerms)]
	}
	customPrompt := in.CustomPrompt
	if contextPrompt != "" {
		if customPrompt != "" {
			customPrompt = contextPrompt + "\n\n" + customPrompt
		} else {
			customPrompt = contextPrompt
		}
	}

	start := time.Now()
	var (
		finalSegments        []models.TranscriptSegment
		quality              models.TranscriptQuality
		timestampsCorrected  bool
		chunkMetadata        []models.AudioChunkMetadata
		candidates           []models.TranscriptCandidate
		selectedCandidateIDs []string
		judgeNotes           []string
		judgeToolUsage       []models.JudgeToolUsage
		resultEdited         bool
	)

	if runDeps.UseJudgePipeline {
		reviewed, err := w.runReviewPipeline(ctx, runDeps, tempPath, metadata, chunkPlan, specs, reg, customPrompt, speakerNames, in.Progress)
		if err != nil {
			w.setStatus(models.StatusError, in.Filename)
			return nil, err
		}
		finalSegments, quality, timestampsCorrected = reviewed.segments, reviewed.quality, reviewed.timestampsCorrected
		chunkMetadata, candidates, selectedCandidateIDs = reviewed.chunkMetadata, reviewed.candidates, reviewed.selectedIDs
		judgeNotes, judgeToolUsage, resultEdited = reviewed.notes, reviewed.toolUsage, reviewed.cleanupApplied
	} else {
		finalSegments, chunkMetadata, err = w.runDirectPipeline(
			ctx, runDeps, tempPath, metadata, chunkPlan, customPrompt, speakerNames, in.Progress,
		)
		if err != nil {
			w.setStatus(models.StatusError, in.Filename)
			return nil, err
		}
		if in.Progress != nil && (runDeps.AutoFormat || runDeps.RemoveFillers) {
			in.Progress("Formatting transcript...", 0.7)
		}
		finalSegments, resultEdited = w.applyOutputCleanup(runDeps, finalSegments)
		needsQuality := !config.IsDirectSpeechModel(runDeps.ModelName)
		if !needsQuality {
			for _, seg := range finalSegments {
				if seg.Speaker == "Untranscribed" {
					needsQuality = true
					break
				}
			}
		}
		if needsQuality {
			if in.Progress != nil {
				in.Progress("Analyzing quality...", 0.8)
			}
			quality = agents.BuildQuality(w.Deps.Quality, finalSegments, metadata.Duration, nil)
		}
	}
	if len(chunkMetadata) > 0 {
		metadata.Chunks = chunkMetadata
		metadata.ChunkCount = len(chunkMetadata)
	}
	if len(skillNotes) > 0 {
		judgeNotes = append(skillNotes, judgeNotes...)
	}

	if in.Progress != nil {
		in.Progress("Finalizing...", 0.9)
	}

	candidateStrategy := runDeps.CandidateStrategy
	if runDeps.UseJudgePipeline {
		candidateStrategy = runDeps.CandidateStrategy
	}
	judgeModelUsed := ""
	if runDeps.UseJudgePipeline {
		judgeModelUsed = runDeps.JudgeModelName
	}
	agentRun := recorder.finish(finalSegments, candidates, selectedCandidateIDs, models.AgentRunCompleted)
	runFinalized = true
	if in.RunFinished != nil {
		in.RunFinished(agentRun)
	}
	transcriptionMode := ""
	if runDeps.TranscriptionMode == config.TranscriptionModeSmart {
		transcriptionMode = runDeps.TranscriptionMode
	}
	if model, ok := config.OpenRouterModels[runDeps.ModelName]; ok && !model.Timed &&
		!slices.ContainsFunc(finalSegments, func(seg models.TranscriptSegment) bool { return seg.Start != nil }) {
		transcriptionMode = config.TranscriptionModeText
	}
	result := &models.TranscriptResult{
		Segments:                  finalSegments,
		Metadata:                  metadata,
		Quality:                   quality,
		ProcessingTime:            time.Since(start).Seconds(),
		ModelUsed:                 runDeps.ModelName,
		TranscriptionMode:         transcriptionMode,
		CreatedAt:                 time.Now().UTC(),
		Edited:                    resultEdited,
		TimestampsCorrected:       timestampsCorrected,
		ExportFormatsAvailable:    []string{"txt", "srt", "json"},
		CandidateStrategy:         candidateStrategy,
		Candidates:                candidates,
		JudgeUsed:                 runDeps.UseJudgePipeline,
		JudgeModelUsed:            judgeModelUsed,
		JudgeSelectedCandidateIDs: dedupePreservingOrder(selectedCandidateIDs),
		JudgeNotes:                judgeNotes,
		JudgeToolUsage:            judgeToolUsage,
		AgentRun:                  agentRun,
	}

	if in.Progress != nil {
		in.Progress("Complete!", 1.0)
	}
	succeeded = true
	return result, nil
}

// validateMinimumAudioTokenBudget rejects work that cannot fit even the audio
// input for its initial Gemini candidates. This check deliberately excludes
// prompts, outputs, judging, retries, and escalations, so passing it does not
// guarantee a run will use the entire remaining budget; failing it means the
// configured run is impossible and should not spend any Gemini quota.
func validateMinimumAudioTokenBudget(durationMS, chunkCount int, deps *config.TranscriptionDeps, specs []config.CandidateSpec) error {
	if deps != nil && config.IsExternalSpeechModel(deps.ModelName) && !deps.UseJudgePipeline {
		return nil
	}
	if deps == nil || durationMS <= 0 || deps.AgentMaxTokens <= 0 {
		return nil
	}
	geminiRuns := 0
	switch {
	case !deps.UseJudgePipeline:
		// The direct pipeline always invokes only the configured primary model.
		geminiRuns = 1
	default:
		// A reviewed run guarantees only its first transcript. Second
		// opinions are the agent's choice, so counting them would reject
		// runs that can complete without any.
		if len(specs) > 0 && specs[0].Kind == "gemini" {
			geminiRuns = 1
		}
	}
	if geminiRuns == 0 {
		return nil
	}
	if chunkCount < 1 {
		chunkCount = 1
	}
	// Each overlapping chunk re-sends its overlap to the model. Gemini's
	// documented audio rate is 32 tokens per second.
	audioMS := int64(durationMS) + int64(chunkCount-1)*int64(deps.ChunkOverlapMS)
	perCandidate := (audioMS*32 + 999) / 1000
	minimum := perCandidate * int64(geminiRuns)
	if minimum <= int64(deps.AgentMaxTokens) {
		return nil
	}
	return &RunBudgetError{
		MinimumTokens: minimum,
		CandidateRuns: geminiRuns,
		MaximumTokens: deps.AgentMaxTokens,
	}
}

func (w *Workflow) setStatus(s models.ProcessingStatus, filename string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.Status = s
	if filename != "" {
		w.CurrentFile = filename
	}
}

// status returns the current processing status under the mutex. The defer in
// Transcribe must use this rather than reading w.Status directly to avoid a
// data race with setStatus (called from worker goroutines via progress paths).
func (w *Workflow) status() models.ProcessingStatus {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.Status
}

func (w *Workflow) createRunDeps() (*config.TranscriptionDeps, error) {
	if err := os.MkdirAll(w.Deps.Transcription.TempDir, 0o755); err != nil {
		return nil, err
	}
	runTemp, err := os.MkdirTemp(w.Deps.Transcription.TempDir, "run_")
	if err != nil {
		return nil, err
	}
	deps := w.Deps.Transcription.WithTempDir(runTemp)
	deps.ApplyModelCapabilities()
	return deps, nil
}

type candidateBucket struct {
	candidate models.TranscriptCandidate
	chunks    [][]models.TranscriptSegment
	notes     []string
}

func parallelMapOrdered[T any, R any](
	ctx context.Context,
	items []T,
	concurrency int,
	fn func(context.Context, int, T) (R, error),
	onComplete func(completed int),
) ([]R, error) {
	if len(items) == 0 {
		return nil, nil
	}
	if concurrency < 1 {
		concurrency = 1
	}
	if concurrency > len(items) {
		concurrency = len(items)
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	type result struct {
		index int
		value R
		err   error
	}
	jobs := make(chan int)
	resultsCh := make(chan result, len(items))
	var wg sync.WaitGroup
	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-runCtx.Done():
					return
				case index, ok := <-jobs:
					if !ok {
						return
					}
					value, err := fn(runCtx, index, items[index])
					if err != nil {
						resultsCh <- result{index: index, err: err}
						cancel()
						return
					}
					resultsCh <- result{index: index, value: value}
				}
			}
		}()
	}

	go func() {
		defer close(jobs)
		for i := range items {
			select {
			case <-runCtx.Done():
				return
			case jobs <- i:
			}
		}
	}()

	go func() {
		wg.Wait()
		close(resultsCh)
	}()

	results := make([]R, len(items))
	completed := 0
	var firstErr error
	for result := range resultsCh {
		if result.err != nil {
			if firstErr == nil {
				firstErr = result.err
			}
			continue
		}
		results[result.index] = result.value
		completed++
		if onComplete != nil {
			onComplete(completed)
		}
	}
	if firstErr != nil {
		return nil, firstErr
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return results, nil
}

func validateSegmentsForChunk(segments []models.TranscriptSegment, unit audio.Chunk) error {
	// Segment timestamps are truncated to whole seconds, while adaptive
	// boundaries sit at silence midpoints with fractional starts.
	start := float64(unit.StartMS / 1000)
	end := float64(unit.EndMS)/1000 + 5
	previous := -1.0
	for index, segment := range segments {
		if err := segment.Validate(); err != nil {
			return fmt.Errorf("segment %d: %w", index, err)
		}
		seconds, _ := segment.TimestampSeconds()
		if seconds < start || seconds > end {
			return fmt.Errorf("segment %d timestamp %.0fs is outside span %.0f-%.0fs", index, seconds, start, end)
		}
		if seconds < previous {
			return fmt.Errorf("segment %d timestamp is not monotonic", index)
		}
		previous = seconds
	}
	return nil
}

func validateCandidateSpecs(specs []config.CandidateSpec) error {
	seen := make(map[string]struct{}, len(specs))
	for index, spec := range specs {
		if strings.TrimSpace(spec.CandidateID) == "" {
			return fmt.Errorf("candidate spec %d has no candidate id", index)
		}
		if _, ok := seen[spec.CandidateID]; ok {
			return fmt.Errorf("duplicate candidate id %q", spec.CandidateID)
		}
		seen[spec.CandidateID] = struct{}{}
		switch spec.Kind {
		case "gemini":
			if strings.TrimSpace(spec.ModelName) == "" {
				return fmt.Errorf("gemini candidate %q has no model", spec.CandidateID)
			}
			if _, ok := config.SupportedGeminiModels[spec.ModelName]; !ok {
				return fmt.Errorf("gemini candidate %q uses unsupported model %q", spec.CandidateID, spec.ModelName)
			}
		case "parakeet":
		case "speech":
			if !config.IsExternalSpeechModel(spec.ModelName) {
				return fmt.Errorf("unsupported speech model %q", spec.ModelName)
			}
		default:
			return fmt.Errorf("candidate %q has unknown kind %q", spec.CandidateID, spec.Kind)
		}
	}
	return nil
}

func resolveCandidateSpecs(deps *config.TranscriptionDeps, reg *skills.Registry) []config.CandidateSpec {
	specs := deps.ResolveCandidateSpecs()
	if reg != nil {
		if plan, ok := reg.StrategyPlan(deps.CandidateStrategy, deps.ModelName, deps.ParakeetModel); ok {
			specs = deps.ResolveCandidateSpecsWith(plan)
		}
	}
	return specs
}

func (w *Workflow) runCandidateSpec(
	ctx context.Context,
	deps *config.TranscriptionDeps,
	spec config.CandidateSpec,
	audioPath string,
	sharedFile *gemini.FileInfo,
	chunkInfo *agents.ChunkInfo,
	customPrompt, previousContext string,
	speakerNames []string,
	audioDuration float64,
) models.TranscriptCandidate {
	if err := ctx.Err(); err != nil {
		return models.TranscriptCandidate{CandidateID: spec.CandidateID, Label: spec.Label, Kind: models.CandidateKind(spec.Kind), ModelName: spec.ModelName, Notes: []string{err.Error()}}
	}
	notes := []string{}
	var segments []models.TranscriptSegment

	switch spec.Kind {
	case "gemini":
		candidateDeps := deps.WithModel(spec.ModelName)
		agent := agents.NewTranscriptionAgent(candidateDeps, w.Client)
		segs, err := agent.Run(ctx, agents.TranscribeInput{
			AudioPath:            audioPath,
			CustomPrompt:         customPrompt,
			ChunkInfo:            chunkInfo,
			PreviousContext:      previousContext,
			SpeakerNames:         speakerNames,
			UploadedFile:         sharedFile,
			AudioDurationSeconds: audioDuration,
		})
		if err != nil {
			notes = append(notes, fmt.Sprintf("%s failed: %v", spec.Label, err))
		} else {
			segments = segs
			notes = append(notes, "Generated by "+spec.ModelName)
		}
	case "speech":
		agent := agents.NewTranscriptionAgent(deps.WithModel(spec.ModelName), w.Client)
		segs, err := agent.Run(ctx, agents.TranscribeInput{
			AudioPath:            audioPath,
			ChunkInfo:            chunkInfo,
			SpeakerNames:         speakerNames,
			AudioDurationSeconds: audioDuration,
		})
		if err != nil {
			notes = append(notes, fmt.Sprintf("%s failed: %v", spec.Label, err))
		} else {
			segments = segs
			notes = append(notes, "Generated by "+spec.ModelName)
		}
	case "parakeet":
		if w.Parakeet == nil {
			notes = append(notes, spec.Label+" unavailable: parakeet sidecar not configured")
		} else {
			segs, err := w.Parakeet.Transcribe(ctx, audioPath, speakerNames)
			if err != nil {
				notes = append(notes, fmt.Sprintf("%s failed: %v", spec.Label, err))
			} else {
				segments = segs
				if chunkInfo != nil && chunkInfo.StartMS > 0 {
					offset := float64(chunkInfo.StartMS) / 1000.0
					for i := range segments {
						segments[i].Timestamp = models.AdjustTimestamp(segments[i].Timestamp, offset)
					}
				}
				notes = append(notes, "Generated by "+spec.ModelName)
			}
		}
	}

	var qualityScore *float64
	if len(segments) > 0 {
		qualitySegments := segments
		if chunkInfo != nil && chunkInfo.StartMS > 0 {
			qualitySegments = relativeSegments(segments, float64(chunkInfo.StartMS)/1000)
		}
		q := agents.BuildQuality(w.Deps.Quality, qualitySegments, audioDuration, nil)
		score := q.OverallScore
		qualityScore = &score
	}

	return models.TranscriptCandidate{
		CandidateID:  spec.CandidateID,
		Label:        spec.Label,
		Kind:         models.CandidateKind(spec.Kind),
		ModelName:    spec.ModelName,
		Segments:     segments,
		QualityScore: qualityScore,
		Notes:        notes,
	}
}

func relativeSegments(segments []models.TranscriptSegment, offset float64) []models.TranscriptSegment {
	out := make([]models.TranscriptSegment, len(segments))
	for i, segment := range segments {
		out[i] = segment
		seconds, err := segment.TimestampSeconds()
		if err == nil {
			out[i].Timestamp = models.FormatTimestamp(seconds - offset)
		}
	}
	return out
}

func (w *Workflow) mergeCandidateBuckets(
	buckets map[string]*candidateBucket,
	speakerNames []string,
	audioDuration float64,
) []models.TranscriptCandidate {
	out := make([]models.TranscriptCandidate, 0, len(buckets))
	for _, b := range buckets {
		merged := b.candidate
		switch {
		case len(b.chunks) == 0:
			merged.Segments = nil
		case len(b.chunks) == 1:
			merged.Segments = b.chunks[0]
		default:
			merged.Segments = agents.MergeChunks(b.chunks)
		}
		if len(speakerNames) > 0 && len(merged.Segments) > 0 {
			merged.Segments = agents.MapSpeakersToContext(merged.Segments, speakerNames)
		}
		if len(merged.Segments) > 0 {
			q := agents.BuildQuality(w.Deps.Quality, merged.Segments, audioDuration, nil)
			score := q.OverallScore
			merged.QualityScore = &score
		}
		merged.Notes = dedupePreservingOrder(b.notes)
		out = append(out, merged)
	}
	return out
}

func (w *Workflow) reviewTimestamps(
	ctx context.Context,
	audioPath string,
	metadata models.AudioMetadata,
	segs []models.TranscriptSegment,
) ([]models.TranscriptSegment, bool, []string, error) {
	if len(segs) == 0 {
		return segs, false, nil, nil
	}
	analysis := agents.AnalyzeTimestampQuality(segs, metadata.Duration)
	notes := []string{"Timestamp review: " + analysis.Reason}
	if analysis.Recommendation != "fix" {
		return segs, false, notes, nil
	}
	if w.Parakeet == nil {
		notes = append(notes, "Skipped Parakeet alignment because no sidecar is configured.")
		return segs, false, notes, nil
	}
	corrected, err := w.Parakeet.Align(ctx, audioPath, segs)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return segs, false, notes, ctxErr
		}
		notes = append(notes, fmt.Sprintf("Parakeet alignment failed: %v", err))
		return segs, false, notes, nil
	}
	if err := validateSegmentsForAudio(corrected, metadata.Duration); err != nil {
		notes = append(notes, "Rejected invalid Parakeet alignment: "+err.Error())
		return segs, false, notes, nil //nolint:nilerr // Invalid optional alignment is rejected without failing transcription.
	}
	if segmentsEqual(segs, corrected) {
		notes = append(notes, "Parakeet alignment ran but did not change timestamps.")
		return segs, false, notes, nil
	}
	notes = append(notes, "Applied Parakeet alignment after judging.")
	return corrected, true, notes, nil
}

func validateSegmentsForAudio(segs []models.TranscriptSegment, duration float64) error {
	previous := -1.0
	for i, segment := range segs {
		if err := segment.Validate(); err != nil {
			return fmt.Errorf("segment %d: %w", i, err)
		}
		seconds, _ := segment.TimestampSeconds()
		if seconds < previous {
			return fmt.Errorf("segment %d timestamp is not monotonic", i)
		}
		if duration > 0 && seconds > duration+5 {
			return fmt.Errorf("segment %d timestamp %.0fs exceeds audio duration %.0fs", i, seconds, duration)
		}
		previous = seconds
	}
	return nil
}

func (w *Workflow) applyOutputCleanup(deps *config.TranscriptionDeps, segs []models.TranscriptSegment) ([]models.TranscriptSegment, bool) {
	if len(segs) == 0 {
		return segs, false
	}
	if deps.AutoFormat {
		formatted, _ := agents.AutoFormatTranscript(w.Deps.Editing, segs)
		if !segmentsEqual(segs, formatted) {
			return formatted, true
		}
		return segs, false
	}
	if deps.RemoveFillers {
		out := make([]models.TranscriptSegment, len(segs))
		changed := false
		for i, seg := range segs {
			cleaned := agents.RemoveFillerWords(seg.Text, w.Deps.Editing.FillerWords)
			if cleaned != "" && cleaned != seg.Text {
				changed = true
				seg.Text = cleaned
				out[i] = seg
				continue
			}
			out[i] = seg
		}
		return out, changed
	}
	return segs, false
}

func (w *Workflow) runDirectPipeline(
	ctx context.Context,
	deps *config.TranscriptionDeps,
	audioPath string,
	metadata models.AudioMetadata,
	chunkPlan []audio.Chunk,
	customPrompt string,
	speakerNames []string,
	progress ProgressFn,
) ([]models.TranscriptSegment, []models.AudioChunkMetadata, error) {
	if !metadata.NeedsChunking {
		if progress != nil {
			progress("Transcribing audio...", 0.5)
		}
		agent := agents.NewTranscriptionAgent(deps, w.Client)
		segs, err := agent.Run(ctx, agents.TranscribeInput{
			AudioPath:            audioPath,
			CustomPrompt:         customPrompt,
			SpeakerNames:         speakerNames,
			AudioDurationSeconds: metadata.Duration,
		})
		if err != nil {
			return nil, nil, err
		}
		if len(speakerNames) > 0 {
			segs = agents.MapSpeakersToContext(segs, speakerNames)
		}
		return segs, nil, nil
	}
	if progress != nil {
		progress("Splitting audio into chunks...", 0.3)
	}
	chunks, err := audio.ExtractChunks(ctx, audioPath, deps.TempDir, chunkPlan)
	if err != nil {
		return nil, nil, err
	}
	chunkMetadata := chunkMetadataFromChunks(chunks)
	if config.IsDirectSpeechModel(deps.ModelName) {
		// Silence-aware boundaries can produce a different count than the estimate.
		if recorder := recorderFromContext(ctx); recorder != nil {
			recorder.mu.Lock()
			recorder.run.Budget.MaxCandidateRuns = len(chunks)
			recorder.run.Budget.MaxInteractionRequests = len(chunks)
			recorder.mu.Unlock()
		}
		segs, err := w.transcribeSpeechChunks(ctx, deps, chunks, progress)
		if err != nil {
			return nil, nil, err
		}
		if len(speakerNames) > 0 {
			segs = agents.MapSpeakersToContext(segs, speakerNames)
		}
		return segs, chunkMetadata, nil
	}
	all := make([][]models.TranscriptSegment, 0, len(chunks))
	previous := ""
	for i, chunk := range chunks {
		if progress != nil {
			progress(fmt.Sprintf("Transcribing chunk %d/%d...", i+1, len(chunks)), 0.3+0.4*(float64(i)/float64(len(chunks))))
		}
		agent := agents.NewTranscriptionAgent(deps, w.Client)
		segs, err := agent.Run(ctx, agents.TranscribeInput{
			AudioPath:            chunk.Path,
			CustomPrompt:         customPrompt,
			ChunkInfo:            &agents.ChunkInfo{Index: chunk.Index, StartMS: chunk.StartMS, EndMS: chunk.EndMS, DurationMS: chunk.DurationMS},
			PreviousContext:      previous,
			SpeakerNames:         speakerNames,
			AudioDurationSeconds: float64(chunk.DurationMS) / 1000,
		})
		if err != nil {
			return nil, nil, err
		}
		all = append(all, segs)
		if len(segs) > 0 && deps.PreserveContext {
			previous = buildFollowupContext(segs)
		}
	}
	if progress != nil {
		progress("Merging transcription chunks...", 0.7)
	}
	merged := agents.MergeChunks(all)
	merged, _ = agents.RepairChunkBoundaries(merged, chunkBoundarySeconds(chunks))
	if len(speakerNames) > 0 {
		merged = agents.MapSpeakersToContext(merged, speakerNames)
	}
	return merged, chunkMetadata, nil
}

// transcribeSpeechChunks transcribes chunks with a direct speech model in
// parallel and stitches them by word timing, which also matches speakers
// across chunks.
func (w *Workflow) transcribeSpeechChunks(ctx context.Context, deps *config.TranscriptionDeps, chunks []audio.Chunk, progress ProgressFn) ([]models.TranscriptSegment, error) {
	all, err := parallelMapOrdered(ctx, chunks, deps.ChunkConcurrency,
		func(ctx context.Context, _ int, chunk audio.Chunk) ([]agents.TimedUnit, error) {
			units, err := agents.NewTranscriptionAgent(deps, w.Client).RunTimed(ctx, agents.TranscribeInput{
				AudioPath:            chunk.Path,
				ChunkInfo:            &agents.ChunkInfo{Index: chunk.Index, StartMS: chunk.StartMS, EndMS: chunk.EndMS, DurationMS: chunk.DurationMS},
				AudioDurationSeconds: float64(chunk.DurationMS) / 1000,
			})
			if errors.Is(err, agents.ErrNoWordAnnotations) || errors.Is(err, agents.ErrNoTranscriptText) {
				// A chunk of silence legitimately has no speech; only flag
				// chunks with audible content that produced no transcript.
				if silent, serr := audio.IsSilent(ctx, chunk.Path); serr == nil && silent {
					return nil, nil
				}
				return []agents.TimedUnit{agents.GapMarker(
					int64(chunk.StartMS), fmt.Sprintf("chunk %d of %d", chunk.Index+1, len(chunks)),
				)}, nil
			}
			return units, err
		}, func(completed int) {
			if progress != nil {
				progress(fmt.Sprintf("Transcribed %d/%d chunks...", completed, len(chunks)), 0.3+0.4*float64(completed)/float64(len(chunks)))
			}
		})
	if err != nil {
		return nil, err
	}
	segs, err := agents.StitchChunkSegments(all, directChunkSpans(chunks))
	if err != nil {
		return nil, fmt.Errorf("stitch chunk transcripts: %w", err)
	}
	return segs, nil
}

// directChunkSpans assigns each chunk the part of the timeline it is
// authoritative for. Seams at a silence boundary cut at the chunk end, which
// is the silence midpoint; fixed seams cut halfway through the overlap so
// neither chunk contributes speech it only heard at its clipped edge.
func directChunkSpans(chunks []audio.Chunk) []agents.ChunkSpan {
	spans := make([]agents.ChunkSpan, len(chunks))
	for i, chunk := range chunks {
		spans[i] = agents.ChunkSpan{StartMS: int64(chunk.StartMS), EndMS: int64(chunk.EndMS)}
	}
	for i := 1; i < len(chunks); i++ {
		prev, cur := chunks[i-1], chunks[i]
		cut := prev.EndMS
		if prev.BoundaryType != audio.BoundarySilence && cur.StartMS < prev.EndMS {
			cut = cur.StartMS + (prev.EndMS-cur.StartMS)/2
		}
		spans[i-1].KeepUntilMS = int64(cut)
		spans[i].KeepFromMS = int64(cut)
	}
	return spans
}

func chunkBoundarySeconds(chunks []audio.Chunk) []float64 {
	if len(chunks) < 2 {
		return nil
	}
	boundaries := make([]float64, 0, len(chunks)-1)
	for i := 0; i < len(chunks)-1; i++ {
		boundaries = append(boundaries, float64(chunks[i].EndMS)/1000.0)
	}
	return boundaries
}

func chunkMetadataFromChunks(chunks []audio.Chunk) []models.AudioChunkMetadata {
	out := make([]models.AudioChunkMetadata, 0, len(chunks))
	for _, chunk := range chunks {
		out = append(out, models.AudioChunkMetadata{
			Index:              chunk.Index,
			StartSeconds:       float64(chunk.StartMS) / 1000.0,
			EndSeconds:         float64(chunk.EndMS) / 1000.0,
			DurationSeconds:    float64(chunk.DurationMS) / 1000.0,
			OverlapSeconds:     float64(chunk.OverlapMS) / 1000.0,
			BoundaryType:       chunk.BoundaryType,
			BoundaryConfidence: chunk.BoundaryConfidence,
		})
	}
	return out
}

func buildFollowupContext(segs []models.TranscriptSegment) string {
	if len(segs) > 5 {
		segs = segs[len(segs)-5:]
	}
	lines := make([]string, len(segs))
	for i, s := range segs {
		lines[i] = fmt.Sprintf("%s: %s", s.Speaker, s.Text)
	}
	return strings.Join(lines, "\n")
}

func buildGapMarker(chunkInfo *agents.ChunkInfo, chunkLabel string) models.TranscriptSegment {
	startMS := 0
	if chunkInfo != nil {
		startMS = chunkInfo.StartMS
	}
	ts := "[00:00:00]"
	if startMS > 0 {
		ts = models.AdjustTimestamp("[00:00:00]", float64(startMS)/1000.0)
	}
	return models.TranscriptSegment{
		Timestamp: ts,
		Speaker:   "Untranscribed",
		Text:      fmt.Sprintf("[no transcript produced for %s]", chunkLabel),
	}
}

func segmentsEqual(a, b []models.TranscriptSegment) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Timestamp != b[i].Timestamp ||
			a[i].Speaker != b[i].Speaker ||
			a[i].Text != b[i].Text {
			return false
		}
		if (a[i].Confidence == nil) != (b[i].Confidence == nil) {
			return false
		}
		if a[i].Confidence != nil && b[i].Confidence != nil && *a[i].Confidence != *b[i].Confidence {
			return false
		}
	}
	return true
}

// routerHint assembles the user's textual context for the skill router.
func routerHint(in TranscribeInput, ctx *models.TranscriptContext) string {
	parts := make([]string, 0, 6)
	if ctx != nil {
		if ctx.Topic != "" {
			parts = append(parts, "Topic: "+ctx.Topic)
		}
		if ctx.CustomInstructions != "" {
			parts = append(parts, "Instructions: "+ctx.CustomInstructions)
		}
		if ctx.LanguageHints != "" {
			parts = append(parts, "Language: "+ctx.LanguageHints)
		}
		if len(ctx.Keywords) > 0 {
			parts = append(parts, "Keywords: "+strings.Join(ctx.Keywords, ", "))
		}
		if len(ctx.TechnicalTerms) > 0 {
			parts = append(parts, "Terms: "+strings.Join(ctx.TechnicalTerms, ", "))
		}
	}
	if in.CustomPrompt != "" {
		parts = append(parts, "Prompt: "+in.CustomPrompt)
	}
	if in.Filename != "" {
		parts = append(parts, "Filename: "+in.Filename)
	}
	if len(parts) == 0 {
		return "No additional context provided."
	}
	return strings.Join(parts, "\n")
}

func dedupePreservingOrder(in []string) []string {
	seen := make(map[string]struct{})
	out := make([]string, 0, len(in))
	for _, v := range in {
		if _, ok := seen[v]; ok {
			continue
		}
		seen[v] = struct{}{}
		out = append(out, v)
	}
	return out
}

func writeUpload(dir, filename string, data []byte) (string, error) {
	safe := sanitizeFilename(filename)
	out := filepath.Join(dir, safe)
	if err := os.WriteFile(out, data, 0o600); err != nil {
		return "", fmt.Errorf("write upload: %w", err)
	}
	return out, nil
}

// stageInputPath gives durable file-path inputs the original extension used
// for MIME detection. The server intentionally persists bytes as audio.bin;
// this private run-scoped alias avoids duplicating the file in the common case.
func stageInputPath(dir, sourcePath, filename string) (string, error) {
	desiredExt := strings.ToLower(filepath.Ext(filename))
	if desiredExt == "" || strings.EqualFold(filepath.Ext(sourcePath), desiredExt) {
		return sourcePath, nil
	}
	destination := filepath.Join(dir, "input"+desiredExt)
	if err := os.Link(sourcePath, destination); err == nil {
		return destination, nil
	}
	absoluteSource, err := filepath.Abs(sourcePath)
	if err == nil {
		if err := os.Symlink(absoluteSource, destination); err == nil {
			return destination, nil
		}
	}

	source, err := os.Open(sourcePath)
	if err != nil {
		return "", fmt.Errorf("open file-path input: %w", err)
	}
	defer source.Close()
	target, err := os.OpenFile(destination, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return "", fmt.Errorf("stage file-path input: %w", err)
	}
	committed := false
	defer func() {
		_ = target.Close()
		if !committed {
			_ = os.Remove(destination)
		}
	}()
	if _, err := io.Copy(target, source); err != nil {
		return "", fmt.Errorf("copy file-path input: %w", err)
	}
	if err := target.Sync(); err != nil {
		return "", fmt.Errorf("sync file-path input: %w", err)
	}
	if err := target.Close(); err != nil {
		return "", fmt.Errorf("close file-path input: %w", err)
	}
	committed = true
	return destination, nil
}

var sanitizeRE = regexp.MustCompile(`[^a-zA-Z0-9._-]`)

var windowsReservedRE = regexp.MustCompile(`(?i)^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$`)

func windowsReservedName(stem string) bool {
	return windowsReservedRE.MatchString(stem)
}

func sanitizeFilename(name string) string {
	base := filepath.Base(name)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	stem = sanitizeRE.ReplaceAllString(stem, "_")
	if stem == "" {
		stem = "upload"
	}
	ext = sanitizeRE.ReplaceAllString(ext, "")
	if ext == "" {
		ext = ".audio"
	}
	// Windows reserves device names such as CON and COM1 with any extension.
	if windowsReservedName(stem) {
		stem = "_" + stem
	}
	result := stem + ext
	// Reject names made only of dots (e.g. "." / ".."), which filepath.Join
	// would resolve to the current/parent directory instead of a contained leaf.
	if strings.Trim(result, ".") == "" {
		return "upload.audio"
	}
	return result
}

// ExportTranscript renders the result as text in the requested format with
// default options. Binary formats such as docx are rejected; use export.Render.
func ExportTranscript(result *models.TranscriptResult, format string) (string, error) {
	info, err := export.Lookup(format)
	if err != nil {
		return "", err
	}
	if info.Binary {
		return "", fmt.Errorf("%s is a binary format; use export.Render", info.Format)
	}
	out, err := export.Render(result, info.Format, export.DefaultOptions())
	return string(out), err
}
