// Package config provides typed configuration containers for the transcription
// workflow. Mirrors dependencies.py from the Python sibling.
package config

import (
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
)

// DefaultTranscriptionModel is the model a run uses when none is named.
const DefaultTranscriptionModel = "gemini-transcribe-1"

// Gemini Transcribe modes. Verbatim returns the literal words with word
// timing and speakers; smart returns cleaned, formatted text without them.
const (
	TranscriptionModeVerbatim = "verbatim"
	TranscriptionModeSmart    = "smart"
)

// TranscriptionModeText is reported on a result, never requested: an
// OpenRouter model returned text without timing or speakers. Like smart text,
// it is exported as a document.
const TranscriptionModeText = "text"

// MaxCustomVocabularyTerms is Gemini Transcribe's custom_vocabulary limit.
const MaxCustomVocabularyTerms = 1000

// Speech models served by providers other than Gemini.
const (
	MetaTranscriptionModel      = "muse-voice-transcribe-1.0"
	MicrosoftTranscriptionModel = "MAI-Transcribe-2.5"
)

// Speech models served through OpenRouter's transcription endpoint, named by
// their OpenRouter slugs.
const (
	OpenRouterMicrosoftModel = "microsoft/mai-transcribe-2.5"
	OpenRouterGeminiModel    = "google/gemini-3.5-transcribe"
	OpenRouterMetaModel      = "meta/muse-voice-transcribe-1.0"
)

// OpenRouterModel is what OpenRouter's transcription catalog
// (GET /api/v1/audio/transcriptions/models, checked 2026-12-15) lists for a
// model. A parameter the catalog does not list is rejected with HTTP 400.
type OpenRouterModel struct {
	Label string
	// Verbose is response_format verbose_json, which carries segments.
	Verbose bool
	// Timed is timestamp_granularities and diarize: word timing and speakers.
	// Without it a request may return text only, which a run places at the
	// start of the section it was transcribed from.
	Timed bool
}

// OpenRouterModels is the allow-list of models a run may use through
// OpenRouter.
var OpenRouterModels = map[string]OpenRouterModel{
	OpenRouterMicrosoftModel: {Label: "MAI-Transcribe 2.5 (OpenRouter)", Verbose: true, Timed: true},
	OpenRouterGeminiModel:    {Label: "Gemini 3.5 Transcribe (OpenRouter)", Verbose: true},
	OpenRouterMetaModel:      {Label: "Muse Voice Transcribe 1.0 (OpenRouter)"},
}

// IsOpenRouterModel reports whether model is served through OpenRouter.
func IsOpenRouterModel(model string) bool {
	_, ok := OpenRouterModels[model]
	return ok
}

// IsExternalSpeechModel reports whether model is served by Meta, Microsoft,
// or OpenRouter and so needs that provider's key instead of a Gemini key.
func IsExternalSpeechModel(model string) bool {
	return model == MetaTranscriptionModel || model == MicrosoftTranscriptionModel || IsOpenRouterModel(model)
}

// IsDirectSpeechModel reports whether model is a dedicated speech model,
// which takes the direct path unless speech review is on.
func IsDirectSpeechModel(model string) bool {
	return model == DefaultTranscriptionModel || IsExternalSpeechModel(model)
}

// DefaultJudgeModel is the review agent's model when none is named.
const DefaultJudgeModel = "gemini-4-hydrogen"

// Chunk durations used when a run does not set one. Gemini Transcribe 1
// accepts 15 minutes per request with diarization, and each request labels
// speakers independently, so fewer, longer chunks keep speakers consistent.
// 14 minutes leaves room for adaptive silence boundaries. Smart mode has no
// diarization, so it is bounded only by how long one synchronous request
// should run. Review-pipeline models compare candidates per span and keep
// short chunks. An OpenRouter model without timing returns text only, and that
// text is placed at the start of its chunk, so those chunks are a minute long.
const (
	DefaultChunkDurationMS           = 120000
	OpenRouterTextChunkDurationMS    = 60000
	TranscribeDefaultChunkDurationMS = 840000
	TranscribeMaxChunkDurationMS     = 900000
	SmartDefaultChunkDurationMS      = 1500000
)

// SupportedGeminiModels is the allow-list of Gemini model identifiers.
var SupportedGeminiModels = map[string]struct{}{
	DefaultTranscriptionModel: {},
	"gemini-3.5-flash-lite":   {},
	"gemini-4-hydrogen":       {},
	"gemini-4-neon":           {},
	"gemini-4-carbon":         {},
}

// GeminiModelAliases redirects retired model names to their replacements, so
// saved settings and scripts keep working.
var GeminiModelAliases = map[string]string{
	"MAI-Transcribe-2":              MicrosoftTranscriptionModel,
	"gemini-3.5-transcribe":         DefaultTranscriptionModel,
	"gemini-3.8-flash":              "gemini-4-hydrogen",
	"gemini-3-flash-preview":        "gemini-4-hydrogen",
	"gemini-3.1-flash-lite":         "gemini-3.5-flash-lite",
	"gemini-3.1-flash-lite-preview": "gemini-3.5-flash-lite",
}

// GeminiModelLabels are the human-friendly labels for each model.
var GeminiModelLabels = map[string]string{
	DefaultTranscriptionModel: "Gemini Transcribe 1",
	"gemini-3.5-flash-lite":   "Gemini 3.5 Flash-Lite",
	"gemini-4-hydrogen":       "Gemini 4 Hydrogen",
	"gemini-4-neon":           "Gemini 4 Neon",
	"gemini-4-carbon":         "Gemini 4 Carbon",
}

// GeminiModelThinkingLevels lists the legal thinking levels per model.
var GeminiModelThinkingLevels = map[string]map[string]struct{}{
	"gemini-3.5-flash-lite": {"minimal": {}, "low": {}, "medium": {}, "high": {}},
	"gemini-4-hydrogen":     {"low": {}, "medium": {}, "high": {}, "xhigh": {}},
	"gemini-4-neon":         {"low": {}, "medium": {}, "high": {}, "xhigh": {}},
	"gemini-4-carbon":       {"low": {}, "medium": {}, "high": {}},
}

// ThinkingLevelFor returns the level to send to model. A run's level is
// validated against its primary model, but the second candidate can support a
// different range, so the closest level that model accepts is used.
func ThinkingLevelFor(model, level string) string {
	if _, ok := GeminiModelThinkingLevels[model][level]; ok {
		return level
	}
	switch level {
	case "minimal":
		return "low"
	case "xhigh":
		return "high"
	}
	return level
}

// GeminiModelMinOutputTokens raises small per-request output caps for models
// whose thinking counts against max_output_tokens and runs long, so reasoning
// does not crowd out the answer. Google recommends raising low caps to 65,536
// for the Gemini 4 models. Carbon answers at most 32,768 tokens per request;
// the client continues longer answers.
var GeminiModelMinOutputTokens = map[string]int{
	"gemini-4-hydrogen": 65536,
	"gemini-4-neon":     65536,
	"gemini-4-carbon":   65536,
}

// CappedOutputTokens applies a request-specific output cap without dropping
// below the model's minimum, and never exceeds the configured maximum.
func CappedOutputTokens(model string, configured, limit int) int {
	return min(configured, max(limit, GeminiModelMinOutputTokens[model]))
}

// SupportedCandidateStrategies is the allow-list of candidate plans.
var SupportedCandidateStrategies = map[string]struct{}{
	"single_gemini":        {},
	"single_speech":        {},
	"dual_gemini":          {},
	"gemini_plus_parakeet": {},
}

// SupportedChunkStrategies is the allow-list of long-audio chunk planners.
var SupportedChunkStrategies = map[string]struct{}{
	"adaptive": {},
	"fixed":    {},
}

// SupportedServiceTiers is the allow-list for Gemini inference service tiers.
var SupportedServiceTiers = map[string]struct{}{
	"":         {},
	"standard": {},
	"flex":     {},
	"priority": {},
}

// NormalizeGeminiModelName accepts optional provider prefixes and aliases.
func NormalizeGeminiModelName(name string) string {
	if strings.HasPrefix(name, "google-gla:") {
		name = strings.SplitN(name, ":", 2)[1]
	}
	if alias, ok := GeminiModelAliases[name]; ok {
		return alias
	}
	return name
}

// FormatGeminiModelLabel returns the human-facing label for a model.
func FormatGeminiModelLabel(name string) string {
	if label, ok := GeminiModelLabels[name]; ok {
		return label
	}
	return "Gemini " + name
}

// ResolveDualGeminiSecondaryModel picks the second model for dual-candidate.
func ResolveDualGeminiSecondaryModel(primary string) string {
	if primary == "gemini-3.5-flash-lite" {
		return "gemini-4-hydrogen"
	}
	return "gemini-3.5-flash-lite"
}

// CandidateSpec describes one candidate transcription run.
type CandidateSpec struct {
	CandidateID string
	Label       string
	Kind        string // "gemini" or "parakeet"
	ModelName   string
}

// TranscriptionDeps holds settings for the transcription agent.
type TranscriptionDeps struct {
	APIKey              string
	MetaAPIKey          string
	AzureSpeechKey      string
	AzureSpeechEndpoint string
	OpenRouterAPIKey    string
	ModelName           string
	JudgeModelName      string
	// LanguageCodes are per-run BCP-47 hints from the user's context. They
	// are sent as transcription_config.language_codes to Gemini Transcribe
	// and as the forced language to MAI-Transcribe when exactly one is set.
	LanguageCodes []string
	// TranscriptionMode is the Gemini Transcribe mode: verbatim (default) or
	// smart. Smart text has no timestamps or speakers.
	TranscriptionMode string
	// CustomVocabulary is sent as transcription_config.custom_vocabulary to
	// Gemini Transcribe and as phraseList to MAI-Transcribe; it comes from
	// the run's names, terms, and keywords.
	CustomVocabulary           []string
	CandidateStrategy          string
	MaxFileSizeMB              int
	ChunkDurationMS            int
	ChunkOverlapMS             int
	ChunkStrategy              string
	ChunkConcurrency           int
	TempDir                    string
	TranscriptionThinkingLevel string
	JudgeThinkingLevel         string
	ServiceTier                string
	MaxOutputTokens            int
	PreserveContext            bool
	AutoFormat                 bool
	RemoveFillers              bool
	FixCapitalization          bool
	ParakeetModel              string
	UseJudgePipeline           bool
	// SpeechReview sends a speech model's transcript to the review agent
	// instead of the default direct path. It has no effect on general-purpose
	// Gemini models, which are always reviewed.
	SpeechReview   bool
	SkillRoots     []string
	UseSkills      bool
	UseSkillRouter bool
	// AgentMaxCandidateRuns caps transcriptions of one span: the primary
	// pass plus the second opinions the review agent may request.
	AgentMaxCandidateRuns int
	// AgentMaxTurns caps how many times the review agent may act before it
	// must finish. AgentMaxListens caps how many audio clips it may re-hear
	// in a short recording; long recordings get more.
	AgentMaxTurns           int
	AgentMaxListens         int
	AgentMaxTokens          int
	AgentMaxWallTimeSeconds int
	tempDirOwned            bool
}

// NewTranscriptionDeps constructs a validated TranscriptionDeps.
func NewTranscriptionDeps(apiKey string, opts ...TranscriptionOption) (*TranscriptionDeps, error) {
	d := &TranscriptionDeps{
		APIKey:                     apiKey,
		MetaAPIKey:                 os.Getenv("META_API_KEY"),
		AzureSpeechKey:             os.Getenv("AZURE_SPEECH_KEY"),
		AzureSpeechEndpoint:        os.Getenv("AZURE_SPEECH_ENDPOINT"),
		OpenRouterAPIKey:           os.Getenv("OPENROUTER_API_KEY"),
		ModelName:                  DefaultTranscriptionModel,
		JudgeModelName:             DefaultJudgeModel,
		CandidateStrategy:          "dual_gemini",
		MaxFileSizeMB:              200,
		ChunkOverlapMS:             5000,
		ChunkStrategy:              "adaptive",
		ChunkConcurrency:           3,
		TranscriptionThinkingLevel: "high",
		JudgeThinkingLevel:         "high",
		MaxOutputTokens:            65536,
		PreserveContext:            true,
		AutoFormat:                 true,
		RemoveFillers:              false,
		FixCapitalization:          true,
		ParakeetModel:              "nvidia/parakeet-ctc-0.6b",
		UseJudgePipeline:           true,
		UseSkills:                  true,
		UseSkillRouter:             false,
		AgentMaxCandidateRuns:      3,
		AgentMaxTurns:              24,
		AgentMaxListens:            12,
		AgentMaxTokens:             1000000,
		AgentMaxWallTimeSeconds:    7200,
	}
	for _, opt := range opts {
		opt(d)
	}
	d.ModelName = NormalizeGeminiModelName(d.ModelName)
	d.JudgeModelName = NormalizeGeminiModelName(d.JudgeModelName)
	d.ServiceTier = NormalizeServiceTier(d.ServiceTier)
	d.TranscriptionMode = strings.TrimSpace(strings.ToLower(d.TranscriptionMode))
	if d.TranscriptionMode == "" {
		d.TranscriptionMode = TranscriptionModeVerbatim
	}
	if d.TranscriptionMode != TranscriptionModeVerbatim && d.TranscriptionMode != TranscriptionModeSmart {
		return nil, fmt.Errorf("unsupported transcription_mode: %s (supported: smart, verbatim)", d.TranscriptionMode)
	}
	smart := d.TranscriptionMode == TranscriptionModeSmart
	if smart && d.ModelName != DefaultTranscriptionModel {
		return nil, fmt.Errorf("transcription_mode smart is only available with %s", DefaultTranscriptionModel)
	}
	if smart && d.SpeechReview {
		return nil, errors.New("transcription_mode smart has no timestamps or speakers and cannot be combined with speech_review")
	}
	openRouter, viaOpenRouter := OpenRouterModels[d.ModelName]
	if viaOpenRouter && !openRouter.Timed && d.SpeechReview {
		return nil, fmt.Errorf("%s returns no word timing through OpenRouter and cannot be combined with speech_review", d.ModelName)
	}
	if d.ChunkDurationMS == 0 {
		d.ChunkDurationMS = DefaultChunkDurationMS
		if viaOpenRouter && !openRouter.Timed {
			d.ChunkDurationMS = OpenRouterTextChunkDurationMS
		}
		if d.ModelName == DefaultTranscriptionModel {
			d.ChunkDurationMS = TranscribeDefaultChunkDurationMS
			if smart {
				d.ChunkDurationMS = SmartDefaultChunkDurationMS
			}
		}
	}
	if _, ok := SupportedGeminiModels[d.ModelName]; !ok && !IsExternalSpeechModel(d.ModelName) {
		return nil, fmt.Errorf("unsupported model: %s (supported: %s)", d.ModelName, sortedKeys(SupportedGeminiModels)+", "+MetaTranscriptionModel+", "+MicrosoftTranscriptionModel+", "+sortedKeys(OpenRouterModels))
	}
	if _, ok := SupportedGeminiModels[d.JudgeModelName]; !ok || d.JudgeModelName == DefaultTranscriptionModel {
		return nil, fmt.Errorf("unsupported judge_model_name: %s (supported: %s)", d.JudgeModelName, sortedKeys(SupportedGeminiModels))
	}
	if _, ok := SupportedCandidateStrategies[d.CandidateStrategy]; !ok {
		return nil, fmt.Errorf("unsupported candidate_strategy: %s (supported: %s)", d.CandidateStrategy, sortedKeys(SupportedCandidateStrategies))
	}
	d.ChunkStrategy = strings.TrimSpace(strings.ToLower(d.ChunkStrategy))
	if _, ok := SupportedChunkStrategies[d.ChunkStrategy]; !ok {
		return nil, fmt.Errorf("unsupported chunk_strategy: %s (supported: %s)", d.ChunkStrategy, sortedKeys(SupportedChunkStrategies))
	}
	if _, ok := SupportedServiceTiers[d.ServiceTier]; !ok {
		return nil, fmt.Errorf("unsupported service_tier: %s (supported: standard, flex, priority)", d.ServiceTier)
	}
	// Keep a valid thinking level for secondary generative candidates. The
	// dedicated transcription request omits thinking entirely.
	thinkingModel := d.ModelName
	if IsDirectSpeechModel(thinkingModel) {
		thinkingModel = DefaultJudgeModel
	}
	level, err := validateThinkingLevel("transcription_thinking_level", thinkingModel, d.TranscriptionThinkingLevel)
	if err != nil {
		return nil, err
	}
	d.TranscriptionThinkingLevel = level
	level, err = validateThinkingLevel("judge_thinking_level", d.JudgeModelName, d.JudgeThinkingLevel)
	if err != nil {
		return nil, err
	}
	d.JudgeThinkingLevel = level
	if d.MaxFileSizeMB < 1 || d.MaxFileSizeMB > 2048 {
		return nil, errors.New("max_file_size_mb must be between 1 and 2048")
	}
	if d.ChunkDurationMS < 10000 || d.ChunkDurationMS > 3600000 {
		return nil, errors.New("chunk_duration_ms must be between 10000 and 3600000")
	}
	if d.ModelName == DefaultTranscriptionModel && !smart {
		maxChunkMS := TranscribeMaxChunkDurationMS
		// Adaptive silence boundaries may extend a chunk by up to 30 seconds.
		if d.ChunkStrategy == "adaptive" {
			maxChunkMS -= 30000
		}
		if d.ChunkDurationMS > maxChunkMS {
			return nil, fmt.Errorf("%s chunk_duration_ms must not exceed %d with %s chunking in verbatim mode", DefaultTranscriptionModel, maxChunkMS, d.ChunkStrategy)
		}
	}
	if smart || (viaOpenRouter && !openRouter.Timed) {
		// Text without word timing cannot be deduplicated where chunks overlap.
		d.ChunkOverlapMS = 0
	}
	if IsExternalSpeechModel(d.ModelName) {
		// Meta documents 10 minutes per request. Microsoft publishes no number,
		// but says diarization is limited to shorter recordings in preview and
		// longer requests time out; failures are reported from 15 minutes.
		// OpenRouter caps an upload at 25 MB, about 13 minutes of the 16 kHz
		// WAV a run sends.
		provider, limit := "meta", 600000
		switch {
		case d.ModelName == MicrosoftTranscriptionModel:
			provider = "microsoft"
		case viaOpenRouter:
			provider = "openrouter"
		}
		if d.ChunkStrategy == "adaptive" {
			limit -= 30000
		}
		if d.ChunkDurationMS > limit {
			return nil, fmt.Errorf("%s chunk_duration_ms must not exceed %d with %s chunking", provider, limit, d.ChunkStrategy)
		}
	}
	if d.ChunkOverlapMS < 0 {
		return nil, errors.New("chunk_overlap_ms must be >= 0")
	}
	if d.ChunkOverlapMS >= d.ChunkDurationMS {
		return nil, errors.New("chunk_overlap_ms must be less than chunk_duration_ms")
	}
	if d.ChunkConcurrency < 1 || d.ChunkConcurrency > 16 {
		return nil, errors.New("chunk_concurrency must be between 1 and 16")
	}
	if d.MaxOutputTokens < 1024 || d.MaxOutputTokens > 65536 {
		return nil, errors.New("max_output_tokens must be between 1024 and 65536")
	}
	if d.AgentMaxCandidateRuns < 1 || d.AgentMaxCandidateRuns > 8 {
		return nil, errors.New("agent_max_candidate_runs must be between 1 and 8")
	}
	if d.AgentMaxTurns < 1 || d.AgentMaxTurns > 100 {
		return nil, errors.New("agent_max_turns must be between 1 and 100")
	}
	if d.AgentMaxListens < 0 || d.AgentMaxListens > 100 {
		return nil, errors.New("agent_max_listens must be between 0 and 100")
	}
	if d.AgentMaxTokens < 10000 || d.AgentMaxTokens > 10000000 {
		return nil, errors.New("agent_max_tokens must be between 10000 and 10000000")
	}
	if d.AgentMaxWallTimeSeconds < 60 || d.AgentMaxWallTimeSeconds > 86400 {
		return nil, errors.New("agent_max_wall_time_seconds must be between 60 and 86400")
	}
	if d.TempDir == "" {
		dir, err := os.MkdirTemp("", "transcriber_")
		if err != nil {
			return nil, fmt.Errorf("create temp dir: %w", err)
		}
		d.TempDir = dir
		d.tempDirOwned = true
	} else if err := os.MkdirAll(d.TempDir, 0o755); err != nil {
		return nil, fmt.Errorf("create temp dir %s: %w", d.TempDir, err)
	}
	d.ApplyModelCapabilities()
	return d, nil
}

// ApplyModelCapabilities selects the direct speech path regardless of stale UI
// or CLI pipeline flags unless SpeechReview opts a speech model into review.
// General-purpose Gemini models retain their settings.
func (d *TranscriptionDeps) ApplyModelCapabilities() {
	if !IsDirectSpeechModel(d.ModelName) {
		return
	}
	if d.SpeechReview {
		// The speech model writes the first transcript; the review agent
		// checks it under the run's settings.
		d.UseJudgePipeline = true
		return
	}
	d.UseJudgePipeline = false
	d.CandidateStrategy = "single_gemini"
	if IsExternalSpeechModel(d.ModelName) {
		d.CandidateStrategy = "single_speech"
	}
	d.UseSkillRouter = false
	d.UseSkills = false
	d.PreserveContext = false
	d.AutoFormat = false
}

// NeedsGeminiKey reports whether the run calls Gemini: every Gemini model,
// and Meta, Microsoft, or OpenRouter when the Gemini review agent checks their
// output.
func (d *TranscriptionDeps) NeedsGeminiKey() bool {
	return !IsExternalSpeechModel(d.ModelName) || d.UseJudgePipeline
}

// NormalizeServiceTier trims and lowercases a Gemini service tier.
func NormalizeServiceTier(tier string) string {
	tier = strings.TrimSpace(strings.ToLower(tier))
	if tier == "standard" {
		return ""
	}
	return tier
}

func sortedKeys[V any](m map[string]V) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return strings.Join(keys, ", ")
}

func validateThinkingLevel(field, model, level string) (string, error) {
	allowed, ok := GeminiModelThinkingLevels[model]
	if !ok {
		return "", fmt.Errorf("unsupported model for %s: %s", field, model)
	}
	if _, ok := allowed[level]; !ok {
		valid := make([]string, 0, len(allowed))
		for k := range allowed {
			valid = append(valid, k)
		}
		sort.Strings(valid)
		return "", fmt.Errorf("invalid %s: %s (allowed for %s: %s)", field, level, model, strings.Join(valid, ", "))
	}
	return level, nil
}

// ResolveCandidateSpecs returns the models a reviewed run may transcribe
// with: the primary first, then those available for second opinions.
func (d *TranscriptionDeps) ResolveCandidateSpecs() []CandidateSpec {
	primary := CandidateSpec{
		CandidateID: strings.ReplaceAll(d.ModelName, "-", "_"),
		Label:       FormatGeminiModelLabel(d.ModelName),
		Kind:        "gemini",
		ModelName:   d.ModelName,
	}
	if IsExternalSpeechModel(d.ModelName) {
		primary = CandidateSpec{CandidateID: d.ModelName, Label: d.ModelName, Kind: "speech", ModelName: d.ModelName}
		if model, ok := OpenRouterModels[d.ModelName]; ok {
			primary.Label = model.Label
		}
	}
	specs := []CandidateSpec{primary}
	switch d.CandidateStrategy {
	case "dual_gemini":
		secondary := ResolveDualGeminiSecondaryModel(d.ModelName)
		specs = append(specs, CandidateSpec{
			CandidateID: strings.ReplaceAll(secondary, "-", "_"),
			Label:       FormatGeminiModelLabel(secondary),
			Kind:        "gemini",
			ModelName:   secondary,
		})
	case "gemini_plus_parakeet":
		specs = append(specs, CandidateSpec{
			CandidateID: "parakeet_audio",
			Label:       "Parakeet Audio",
			Kind:        "parakeet",
			ModelName:   d.ParakeetModel,
		})
	}
	return specs
}

// ResolveCandidateSpecsWith returns plan when a skill supplied a non-empty
// candidate plan, otherwise it falls back to the built-in strategy resolution.
func (d *TranscriptionDeps) ResolveCandidateSpecsWith(plan []CandidateSpec) []CandidateSpec {
	if len(plan) > 0 {
		return plan
	}
	return d.ResolveCandidateSpecs()
}

// Clone returns a shallow copy with optional overrides.
func (d *TranscriptionDeps) Clone() *TranscriptionDeps {
	clone := *d
	return &clone
}

// WithModel returns a clone using the given model name.
func (d *TranscriptionDeps) WithModel(model string) *TranscriptionDeps {
	c := d.Clone()
	c.ModelName = model
	return c
}

// WithTempDir returns a clone using a different temp dir.
func (d *TranscriptionDeps) WithTempDir(dir string) *TranscriptionDeps {
	c := d.Clone()
	c.TempDir = dir
	c.tempDirOwned = false
	return c
}

// Cleanup removes the deps' temp directory.
func (d *TranscriptionDeps) Cleanup() error {
	if d.TempDir == "" || !d.tempDirOwned {
		return nil
	}
	return os.RemoveAll(d.TempDir)
}

// TranscriptionOption configures TranscriptionDeps at construction time.
type TranscriptionOption func(*TranscriptionDeps)

// WithModelName sets the model that transcribes the audio. Retired names are
// replaced by their successors during validation.
func WithModelName(name string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ModelName = name }
}

// WithJudgeModelName sets the review agent's model.
func WithJudgeModelName(name string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.JudgeModelName = name }
}

// WithCandidateStrategy selects which models may give second opinions.
func WithCandidateStrategy(s string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.CandidateStrategy = s }
}

// WithMetaAPIKey sets the Meta key when one is given; otherwise META_API_KEY
// from the environment is kept.
func WithMetaAPIKey(key string) TranscriptionOption {
	return func(d *TranscriptionDeps) {
		if strings.TrimSpace(key) != "" {
			d.MetaAPIKey = strings.TrimSpace(key)
		}
	}
}

// WithOpenRouterAPIKey sets the OpenRouter key when one is given; otherwise
// OPENROUTER_API_KEY from the environment is kept.
func WithOpenRouterAPIKey(key string) TranscriptionOption {
	return func(d *TranscriptionDeps) {
		if strings.TrimSpace(key) != "" {
			d.OpenRouterAPIKey = strings.TrimSpace(key)
		}
	}
}

// WithAzureSpeech sets the Azure Speech key and endpoint when given;
// otherwise the AZURE_SPEECH_* environment values are kept.
func WithAzureSpeech(key, endpoint string) TranscriptionOption {
	return func(d *TranscriptionDeps) {
		if strings.TrimSpace(key) != "" {
			d.AzureSpeechKey = strings.TrimSpace(key)
		}
		if strings.TrimSpace(endpoint) != "" {
			d.AzureSpeechEndpoint = strings.TrimSpace(endpoint)
		}
	}
}

// WithTranscriptionMode selects Gemini Transcribe's verbatim or smart mode.
func WithTranscriptionMode(mode string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.TranscriptionMode = mode }
}

// WithSpeechReview opts speech models into the review pipeline.
func WithSpeechReview(v bool) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.SpeechReview = v }
}

// WithUseJudgePipeline asks for a reviewed run. ApplyModelCapabilities has
// the final say: it depends on the model and on SpeechReview.
func WithUseJudgePipeline(v bool) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.UseJudgePipeline = v }
}

// WithAutoFormat turns transcript formatting on or off.
func WithAutoFormat(v bool) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.AutoFormat = v }
}

// WithRemoveFillers drops filler words such as "um" from the transcript.
func WithRemoveFillers(v bool) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.RemoveFillers = v }
}

// WithThinkingLevels sets the thinking level for transcription and for the
// review agent.
func WithThinkingLevels(transcription, judge string) TranscriptionOption {
	return func(d *TranscriptionDeps) {
		d.TranscriptionThinkingLevel = transcription
		d.JudgeThinkingLevel = judge
	}
}

// WithServiceTier selects the Gemini service tier, such as flex.
func WithServiceTier(tier string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ServiceTier = tier }
}

// WithChunkDurationMS sets the chunk length. Zero picks the model's default.
func WithChunkDurationMS(v int) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ChunkDurationMS = v }
}

// WithChunkOverlapMS sets how much audio neighboring chunks share.
func WithChunkOverlapMS(v int) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ChunkOverlapMS = v }
}

// WithChunkStrategy selects fixed-length chunks or chunks cut at silence.
func WithChunkStrategy(v string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ChunkStrategy = v }
}

// WithChunkConcurrency sets how many chunks are transcribed at once.
func WithChunkConcurrency(v int) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ChunkConcurrency = v }
}

// WithMaxFileSizeMB sets the largest accepted audio file.
func WithMaxFileSizeMB(v int) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.MaxFileSizeMB = v }
}

// WithTempDir uses dir for working files. The caller owns dir: Cleanup
// leaves it in place.
func WithTempDir(dir string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.TempDir = dir }
}

// WithParakeetModel names the model the Parakeet sidecar loads.
func WithParakeetModel(name string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.ParakeetModel = name }
}

// WithSkillRoots sets the folders that skills are loaded from.
func WithSkillRoots(roots ...string) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.SkillRoots = roots }
}

// WithUseSkills turns skill packs on or off.
func WithUseSkills(v bool) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.UseSkills = v }
}

// WithUseSkillRouter lets a model pick the format skill instead of the
// run's settings.
func WithUseSkillRouter(v bool) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.UseSkillRouter = v }
}

// WithAgentBudgets sets the review agent's limits: transcriptions per span
// (the primary pass plus second opinions), turns, and audio clips re-heard.
func WithAgentBudgets(candidateRuns, turns, listens int) TranscriptionOption {
	return func(d *TranscriptionDeps) {
		d.AgentMaxCandidateRuns = candidateRuns
		d.AgentMaxTurns = turns
		d.AgentMaxListens = listens
	}
}

// WithAgentMaxTokens caps the tokens one reviewed run may spend.
func WithAgentMaxTokens(v int) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.AgentMaxTokens = v }
}

// WithAgentMaxWallTimeSeconds caps how long one reviewed run may take.
func WithAgentMaxWallTimeSeconds(v int) TranscriptionOption {
	return func(d *TranscriptionDeps) { d.AgentMaxWallTimeSeconds = v }
}

// EditingDeps mirrors the editing options.
type EditingDeps struct {
	EnableAutoCorrect     bool
	PreserveTimestamps    bool
	MaxUndoHistory        int
	RemoveFillers         bool
	SentenceCase          bool
	RemoveExtraSpaces     bool
	FixPunctuationSpacing bool
	FillerWords           []string
	Replacements          map[string]string
}

// DefaultEditingDeps returns the defaults used by the Python version.
func DefaultEditingDeps() EditingDeps {
	return EditingDeps{
		EnableAutoCorrect:     true,
		PreserveTimestamps:    true,
		MaxUndoHistory:        50,
		RemoveFillers:         false,
		SentenceCase:          false,
		RemoveExtraSpaces:     true,
		FixPunctuationSpacing: false,
		FillerWords: []string{
			"um", "uh", "like", "you know", "I mean",
			"sort of", "kind of", "basically", "actually",
		},
		Replacements: nil,
	}
}

// QualityDeps mirrors the quality validator settings.
type QualityDeps struct {
	MinSentenceLength     int
	MaxSentenceLength     int
	TargetReadability     float64
	MinVocabularyRichness float64
	MaxPunctuationDensity float64
	MinTimestampCoverage  float64
	DetectGrammarIssues   bool
	DetectConsistency     bool
	DetectFormatting      bool
	Weights               map[string]float64
}

// DefaultQualityDeps returns the defaults from quality_validator.py.
func DefaultQualityDeps() QualityDeps {
	return QualityDeps{
		MinSentenceLength:     3,
		MaxSentenceLength:     50,
		TargetReadability:     70.0,
		MinVocabularyRichness: 30.0,
		MaxPunctuationDensity: 0.15,
		MinTimestampCoverage:  80.0,
		DetectGrammarIssues:   true,
		DetectConsistency:     true,
		DetectFormatting:      true,
		Weights: map[string]float64{
			"readability":        0.25,
			"vocabulary":         0.15,
			"sentence_variety":   0.15,
			"punctuation":        0.10,
			"consistency":        0.10,
			"timestamp_coverage": 0.25,
		},
	}
}

// AppDeps bundles all per-run dependencies.
type AppDeps struct {
	Transcription *TranscriptionDeps
	Editing       EditingDeps
	Quality       QualityDeps
	DebugMode     bool
	LogLevel      string
	EnableMetrics bool
}

// NewAppDeps builds an AppDeps from an API key and transcription options.
func NewAppDeps(apiKey string, opts ...TranscriptionOption) (*AppDeps, error) {
	t, err := NewTranscriptionDeps(apiKey, opts...)
	if err != nil {
		return nil, err
	}
	editing := DefaultEditingDeps()
	editing.RemoveFillers = t.RemoveFillers
	return &AppDeps{
		Transcription: t,
		Editing:       editing,
		Quality:       DefaultQualityDeps(),
		DebugMode:     false,
		LogLevel:      "INFO",
		EnableMetrics: true,
	}, nil
}

// Cleanup releases owned resources.
func (a *AppDeps) Cleanup() error {
	if a.Transcription == nil {
		return nil
	}
	return a.Transcription.Cleanup()
}
