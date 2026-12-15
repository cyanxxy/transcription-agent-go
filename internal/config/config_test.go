package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRemovedFlashModelsAreRejected(t *testing.T) {
	for _, model := range []string{"gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash"} {
		for _, option := range []TranscriptionOption{WithModelName(model), WithJudgeModelName(model)} {
			deps, err := NewTranscriptionDeps("test", option)
			if deps != nil {
				deps.Cleanup()
			}
			if err == nil {
				t.Errorf("removed model %s was accepted", model)
			}
		}
	}
}

func TestGemini4HydrogenThinkingLevels(t *testing.T) {
	for _, level := range []string{"minimal", "low", "medium", "high", "xhigh"} {
		deps, err := NewTranscriptionDeps("test", WithModelName("gemini-4-hydrogen"), WithJudgeModelName("gemini-4-hydrogen"), WithThinkingLevels(level, level))
		if deps != nil {
			deps.Cleanup()
		}
		if (err != nil) != (level == "minimal") {
			t.Errorf("level=%s error=%v", level, err)
		}
	}
}

// The second candidate inherits the run's level, which its model may reject.
func TestThinkingLevelForOtherModels(t *testing.T) {
	for _, c := range []struct{ model, level, want string }{
		{"gemini-4-hydrogen", "xhigh", "xhigh"},
		{"gemini-4-hydrogen", "minimal", "low"},
		{"gemini-3.5-flash-lite", "xhigh", "high"},
		{"gemini-3.5-flash-lite", "minimal", "minimal"},
		{"gemini-4-neon", "xhigh", "xhigh"},
		{"gemini-4-neon", "minimal", "low"},
	} {
		if got := ThinkingLevelFor(c.model, c.level); got != c.want {
			t.Errorf("ThinkingLevelFor(%q, %q) = %q, want %q", c.model, c.level, got, c.want)
		}
	}
}

func TestGemini4NeonThinkingLevels(t *testing.T) {
	for _, level := range []string{"minimal", "low", "medium", "high", "xhigh"} {
		deps, err := NewTranscriptionDeps("test", WithModelName("gemini-4-neon"), WithJudgeModelName("gemini-4-neon"), WithThinkingLevels(level, level))
		if deps != nil {
			deps.Cleanup()
		}
		if (err != nil) != (level == "minimal") {
			t.Errorf("level=%s error=%v", level, err)
		}
	}
}

func TestCappedOutputTokens(t *testing.T) {
	cases := []struct {
		model             string
		configured, limit int
		want              int
	}{
		{"gemini-4-hydrogen", 65536, 4096, 65536},
		{"gemini-3.5-flash-lite", 65536, 4096, 4096},
		{"gemini-4-neon", 65536, 4096, 65536},
		{"gemini-4-neon", 16384, 4096, 16384},
		{"gemini-4-hydrogen", 2048, 4096, 2048},
	}
	for _, c := range cases {
		if got := CappedOutputTokens(c.model, c.configured, c.limit); got != c.want {
			t.Errorf("CappedOutputTokens(%q, %d, %d) = %d, want %d", c.model, c.configured, c.limit, got, c.want)
		}
	}
}

func TestNormalizeGeminiModelName(t *testing.T) {
	cases := map[string]string{
		"gemini-4-hydrogen":                 "gemini-4-hydrogen",
		"gemini-3.8-flash":                  "gemini-4-hydrogen",
		"google-gla:gemini-3.8-flash":       "gemini-4-hydrogen",
		"gemini-3-flash-preview":            "gemini-4-hydrogen",
		"google-gla:gemini-3-flash-preview": "gemini-4-hydrogen",
		"gemini-3.1-flash-lite-preview":     "gemini-3.5-flash-lite",
		"gemini-3.1-flash-lite":             "gemini-3.5-flash-lite",
	}
	for in, want := range cases {
		got := NormalizeGeminiModelName(in)
		if got != want {
			t.Errorf("NormalizeGeminiModelName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestResolveCandidateSpecsDualGemini(t *testing.T) {
	deps, err := NewTranscriptionDeps("test",
		WithModelName("gemini-4-hydrogen"),
		WithCandidateStrategy("dual_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 2 {
		t.Fatalf("expected 2 specs, got %d", len(specs))
	}
	if specs[0].ModelName != "gemini-4-hydrogen" {
		t.Errorf("primary model = %s", specs[0].ModelName)
	}
	if specs[1].ModelName != "gemini-3.5-flash-lite" {
		t.Errorf("secondary model = %s", specs[1].ModelName)
	}
}

func TestLegacyFlashPreviewAliasUsesCurrentGAReplacement(t *testing.T) {
	deps, err := NewTranscriptionDeps("test",
		WithModelName("gemini-3-flash-preview"),
		WithJudgeModelName("google-gla:gemini-3-flash-preview"),
		WithCandidateStrategy("single_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ModelName != "gemini-4-hydrogen" || deps.JudgeModelName != "gemini-4-hydrogen" {
		t.Fatalf("preview aliases not migrated: primary=%s judge=%s", deps.ModelName, deps.JudgeModelName)
	}
}

func TestSupportsStableGemini31FlashLite(t *testing.T) {
	deps, err := NewTranscriptionDeps("test",
		WithModelName("gemini-3.5-flash-lite"),
		WithJudgeModelName("gemini-3.1-flash-lite-preview"),
		WithCandidateStrategy("single_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ModelName != "gemini-3.5-flash-lite" {
		t.Errorf("model = %s", deps.ModelName)
	}
	if deps.JudgeModelName != "gemini-3.5-flash-lite" {
		t.Errorf("judge model = %s", deps.JudgeModelName)
	}
}

func TestSupportsGemini38Flash(t *testing.T) {
	deps, err := NewTranscriptionDeps("test",
		WithModelName("gemini-4-hydrogen"),
		WithJudgeModelName("gemini-4-hydrogen"),
		WithCandidateStrategy("single_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ModelName != "gemini-4-hydrogen" {
		t.Errorf("model = %s", deps.ModelName)
	}
	if deps.JudgeModelName != "gemini-4-hydrogen" {
		t.Errorf("judge model = %s", deps.JudgeModelName)
	}
}

func TestSupportsCurrentGeminiFlashModels(t *testing.T) {
	for _, model := range []string{"gemini-4-hydrogen", "gemini-3.5-flash-lite"} {
		t.Run(model, func(t *testing.T) {
			deps, err := NewTranscriptionDeps("test",
				WithModelName(model),
				WithJudgeModelName(model),
				WithCandidateStrategy("single_gemini"),
			)
			if err != nil {
				t.Fatal(err)
			}
			defer deps.Cleanup()
			if deps.ModelName != model || deps.JudgeModelName != model {
				t.Fatalf("models = primary=%s judge=%s, want %s", deps.ModelName, deps.JudgeModelName, model)
			}
		})
	}
}

func TestResolveCandidateSpecsDualGemini4Hydrogen(t *testing.T) {
	deps, err := NewTranscriptionDeps("test",
		WithModelName("gemini-4-hydrogen"),
		WithCandidateStrategy("dual_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 2 {
		t.Fatalf("expected 2 specs, got %d", len(specs))
	}
	if specs[0].ModelName != "gemini-4-hydrogen" {
		t.Errorf("primary model = %s", specs[0].ModelName)
	}
	if specs[0].Label != "Gemini 4 Hydrogen" {
		t.Errorf("primary label = %s", specs[0].Label)
	}
	if specs[1].ModelName != "gemini-3.5-flash-lite" {
		t.Errorf("secondary model = %s", specs[1].ModelName)
	}
}

func TestDefaultsUseCurrentGeminiModels(t *testing.T) {
	deps, err := NewTranscriptionDeps("test")
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ModelName != "gemini-transcribe-1" || deps.JudgeModelName != "gemini-4-hydrogen" {
		t.Fatalf("unexpected model defaults: primary=%s judge=%s", deps.ModelName, deps.JudgeModelName)
	}
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 1 || specs[0].ModelName != DefaultTranscriptionModel {
		t.Fatalf("unexpected default evidence plan: %#v", specs)
	}
	if deps.AgentMaxWallTimeSeconds != 7200 {
		t.Fatalf("default max wall time = %d, want 7200", deps.AgentMaxWallTimeSeconds)
	}
}

func TestTranscribeModelConstraints(t *testing.T) {
	for _, tc := range []struct {
		name      string
		opts      []TranscriptionOption
		wantError bool
	}{
		{"prefixed", []TranscriptionOption{WithModelName("google-gla:gemini-transcribe-1")}, false},
		{"replaced_model", []TranscriptionOption{WithModelName("gemini-3.5-transcribe")}, false},
		{"judge", []TranscriptionOption{WithJudgeModelName("gemini-transcribe-1")}, true},
		{"replaced_judge", []TranscriptionOption{WithJudgeModelName("gemini-3.5-transcribe")}, true},
		{"fixed_limit", []TranscriptionOption{WithChunkStrategy("fixed"), WithChunkDurationMS(900000)}, false},
		{"fixed_over_limit", []TranscriptionOption{WithChunkStrategy("fixed"), WithChunkDurationMS(900001)}, true},
		{"adaptive_limit", []TranscriptionOption{WithChunkDurationMS(870000)}, false},
		{"adaptive_over_limit", []TranscriptionOption{WithChunkDurationMS(870001)}, true},
		{"smart_long_chunk", []TranscriptionOption{WithTranscriptionMode("smart"), WithChunkDurationMS(3600000)}, false},
		{"smart_mode_case", []TranscriptionOption{WithTranscriptionMode(" Smart ")}, false},
		{"unknown_mode", []TranscriptionOption{WithTranscriptionMode("tidy")}, true},
		{"smart_other_model", []TranscriptionOption{WithModelName("gemini-4-hydrogen"), WithTranscriptionMode("smart")}, true},
		{"smart_speech_review", []TranscriptionOption{WithTranscriptionMode("smart"), WithSpeechReview(true)}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			deps, err := NewTranscriptionDeps("test", tc.opts...)
			if deps != nil {
				defer deps.Cleanup()
			}
			if (err != nil) != tc.wantError {
				t.Fatalf("error=%v wantError=%v", err, tc.wantError)
			}
		})
	}
}

func TestChunkDurationDefaultsByModel(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []TranscriptionOption
		want int
	}{
		{"transcribe", nil, TranscribeDefaultChunkDurationMS},
		{"transcribe_explicit", []TranscriptionOption{WithChunkDurationMS(60000)}, 60000},
		{"flash", []TranscriptionOption{WithModelName(DefaultJudgeModel)}, DefaultChunkDurationMS},
		{"meta", []TranscriptionOption{WithModelName(MetaTranscriptionModel)}, DefaultChunkDurationMS},
	} {
		t.Run(tc.name, func(t *testing.T) {
			deps, err := NewTranscriptionDeps("test", tc.opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer deps.Cleanup()
			if deps.ChunkDurationMS != tc.want {
				t.Fatalf("chunk duration = %d, want %d", deps.ChunkDurationMS, tc.want)
			}
		})
	}
}

func TestAgentMaxWallTimeCanBeConfigured(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithAgentMaxWallTimeSeconds(7200))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.AgentMaxWallTimeSeconds != 7200 {
		t.Fatalf("max wall time = %d, want 7200", deps.AgentMaxWallTimeSeconds)
	}
}

func TestResolveCandidateSpecsParakeet(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithModelName("gemini-4-hydrogen"),
		WithCandidateStrategy("gemini_plus_parakeet"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 2 {
		t.Fatalf("expected 2 specs, got %d", len(specs))
	}
	if specs[1].Kind != "parakeet" {
		t.Errorf("expected parakeet kind, got %s", specs[1].Kind)
	}
}

func TestResolveCandidateSpecsSingleGemini(t *testing.T) {
	deps, err := NewTranscriptionDeps("test",
		WithCandidateStrategy("single_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 1 {
		t.Fatalf("expected 1 spec, got %d", len(specs))
	}
	if specs[0].Kind != "gemini" {
		t.Errorf("kind = %q, want gemini", specs[0].Kind)
	}
	if specs[0].ModelName != deps.ModelName {
		t.Errorf("model = %q, want configured primary %q", specs[0].ModelName, deps.ModelName)
	}
}

func TestResolveCandidateSpecsDualGeminiDistinct(t *testing.T) {
	configuredPrimary := "gemini-3-flash-preview"
	normalizedPrimary := "gemini-4-hydrogen"
	deps, err := NewTranscriptionDeps("test",
		WithModelName(configuredPrimary),
		WithCandidateStrategy("dual_gemini"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 2 {
		t.Fatalf("expected 2 specs, got %d", len(specs))
	}
	if specs[0].Kind != "gemini" || specs[1].Kind != "gemini" {
		t.Errorf("both specs should be gemini; got %q and %q", specs[0].Kind, specs[1].Kind)
	}
	if specs[0].ModelName == specs[1].ModelName {
		t.Errorf("expected distinct models, both = %q", specs[0].ModelName)
	}
	if specs[0].ModelName != normalizedPrimary {
		t.Errorf("primary model = %q, want %q", specs[0].ModelName, normalizedPrimary)
	}
	wantSecondary := ResolveDualGeminiSecondaryModel(normalizedPrimary)
	if specs[1].ModelName != wantSecondary {
		t.Errorf("secondary model = %q, want %q", specs[1].ModelName, wantSecondary)
	}
}

func TestResolveCandidateSpecsParakeetDetails(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithModelName("gemini-4-hydrogen"),
		WithCandidateStrategy("gemini_plus_parakeet"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	specs := deps.ResolveCandidateSpecs()
	if len(specs) != 2 {
		t.Fatalf("expected 2 specs, got %d", len(specs))
	}
	if specs[1].Kind != "parakeet" {
		t.Errorf("second spec kind = %q, want parakeet", specs[1].Kind)
	}
	if specs[1].ModelName != deps.ParakeetModel {
		t.Errorf("second spec model = %q, want parakeet model %q", specs[1].ModelName, deps.ParakeetModel)
	}
	if specs[1].CandidateID != "parakeet_audio" {
		t.Errorf("second spec candidate id = %q, want parakeet_audio", specs[1].CandidateID)
	}
}

func TestResolveDualGeminiSecondaryModel(t *testing.T) {
	for primary := range SupportedGeminiModels {
		t.Run(primary, func(t *testing.T) {
			secondary := ResolveDualGeminiSecondaryModel(primary)
			if secondary == primary {
				t.Errorf("secondary == primary (%q); expected a distinct model", primary)
			}
			if _, ok := SupportedGeminiModels[secondary]; !ok {
				t.Errorf("secondary %q is not a supported model", secondary)
			}
		})
	}
}

func TestAcceptsServiceTier(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithServiceTier("flex"))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ServiceTier != "flex" {
		t.Errorf("service tier = %s", deps.ServiceTier)
	}
}

func TestChunkConcurrencyDefaultsAndCanBeConfigured(t *testing.T) {
	deps, err := NewTranscriptionDeps("test")
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ChunkConcurrency != 3 {
		t.Fatalf("default chunk concurrency = %d", deps.ChunkConcurrency)
	}
	if deps.ChunkStrategy != "adaptive" {
		t.Fatalf("default chunk strategy = %s, want adaptive", deps.ChunkStrategy)
	}

	deps, err = NewTranscriptionDeps("test", WithChunkConcurrency(5))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ChunkConcurrency != 5 {
		t.Errorf("chunk concurrency = %d", deps.ChunkConcurrency)
	}
}

func TestChunkStrategyCanBeConfigured(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithChunkStrategy("fixed"))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.ChunkStrategy != "fixed" {
		t.Fatalf("chunk strategy = %s, want fixed", deps.ChunkStrategy)
	}
}

func TestRejectsBadChunkStrategy(t *testing.T) {
	_, err := NewTranscriptionDeps("test", WithChunkStrategy("magic"))
	if err == nil {
		t.Fatal("expected chunk-strategy error")
	}
}

func TestRejectsBadChunkConcurrency(t *testing.T) {
	_, err := NewTranscriptionDeps("test", WithChunkConcurrency(0))
	if err == nil {
		t.Fatal("expected chunk-concurrency error")
	}
}

func TestRejectsBadServiceTier(t *testing.T) {
	_, err := NewTranscriptionDeps("test", WithServiceTier("express"))
	if err == nil {
		t.Fatal("expected service-tier error")
	}
}

func TestRejectsUnsupportedModel(t *testing.T) {
	_, err := NewTranscriptionDeps("test", WithModelName("gemini-99"))
	if err == nil {
		t.Fatal("expected error for unsupported model")
	}
}

func TestRejectsBadThinkingLevel(t *testing.T) {
	_, err := NewTranscriptionDeps("test",
		WithModelName("gemini-4-hydrogen"),
		WithThinkingLevels("minimum", "high"),
	)
	if err == nil {
		t.Fatal("expected thinking-level error")
	}
}

func TestRejectsRemovedProPreviewModels(t *testing.T) {
	for _, model := range []string{"gemini-3-pro-preview", "gemini-3.1-pro-preview"} {
		t.Run(model, func(t *testing.T) {
			if _, err := NewTranscriptionDeps("test", WithModelName(model)); err == nil {
				t.Fatalf("removed model %q was accepted", model)
			}
		})
	}
}

func TestRejectsUnsafeResourceBounds(t *testing.T) {
	tests := []TranscriptionOption{
		WithMaxFileSizeMB(0), WithMaxFileSizeMB(2049),
		WithChunkDurationMS(9999), WithChunkDurationMS(3600001),
		WithChunkConcurrency(17),
		WithAgentBudgets(0, 24, 12), WithAgentBudgets(9, 24, 12),
		WithAgentBudgets(3, 0, 12), WithAgentBudgets(3, 101, 12),
		WithAgentBudgets(3, 24, -1), WithAgentBudgets(3, 24, 101),
		WithAgentMaxTokens(9999),
		WithAgentMaxWallTimeSeconds(59), WithAgentMaxWallTimeSeconds(86401),
	}
	for index, option := range tests {
		if deps, err := NewTranscriptionDeps("test", option); err == nil {
			_ = deps.Cleanup()
			t.Errorf("case %d accepted an unsafe bound", index)
		}
	}
}

func TestCleanupPreservesCallerOwnedTempRoot(t *testing.T) {
	root := t.TempDir()
	marker := filepath.Join(root, "keep")
	if err := os.WriteFile(marker, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	deps, err := NewTranscriptionDeps("test", WithTempDir(root))
	if err != nil {
		t.Fatal(err)
	}
	if err := deps.Cleanup(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("cleanup removed caller-owned temp root: %v", err)
	}
}

func TestTranscribeDisablesGenerativePipelineFlags(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithUseJudgePipeline(true), WithUseSkillRouter(true), WithUseSkills(true), WithCandidateStrategy("dual_gemini"))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	if deps.UseJudgePipeline || deps.UseSkillRouter || deps.UseSkills || deps.PreserveContext || deps.AutoFormat {
		t.Fatalf("unexpected generative settings: %#v", deps)
	}
	if deps.CandidateStrategy != "single_gemini" {
		t.Fatal(deps.CandidateStrategy)
	}
}

func TestExternalSpeechCapabilities(t *testing.T) {
	for _, model := range []string{MetaTranscriptionModel, MicrosoftTranscriptionModel} {
		d, err := NewTranscriptionDeps("", WithModelName(model))
		if err != nil {
			t.Fatal(err)
		}
		defer d.Cleanup()
		if d.UseJudgePipeline || d.UseSkills || d.UseSkillRouter || d.CandidateStrategy != "single_speech" {
			t.Fatalf("speech model enabled agents: %+v", d)
		}
		specs := d.ResolveCandidateSpecs()
		if len(specs) != 1 || specs[0].Kind != "speech" {
			t.Fatal(specs)
		}
	}
}

func TestExternalChunkLimitIncludesAdaptiveExtension(t *testing.T) {
	for _, tc := range []struct {
		strategy string
		duration int
		valid    bool
	}{
		{"fixed", 600000, true}, {"fixed", 600001, false}, {"adaptive", 570000, true}, {"adaptive", 570001, false},
	} {
		for _, model := range []string{MetaTranscriptionModel, MicrosoftTranscriptionModel} {
			d, err := NewTranscriptionDeps("", WithModelName(model), WithChunkStrategy(tc.strategy), WithChunkDurationMS(tc.duration))
			if d != nil {
				d.Cleanup()
			}
			if (err == nil) != tc.valid {
				t.Fatalf("%s %+v: %v", model, tc, err)
			}
		}
	}
}

func TestSpeechReviewKeepsSpeechModelAsPrimaryCandidate(t *testing.T) {
	cases := []struct {
		model, wantKind string
		review          bool
		wantSpecs       int
		wantJudge       bool
	}{
		{DefaultTranscriptionModel, "gemini", false, 1, false},
		{DefaultTranscriptionModel, "gemini", true, 2, true},
		{MetaTranscriptionModel, "speech", false, 1, false},
		{MicrosoftTranscriptionModel, "speech", true, 2, true},
	}
	for _, tc := range cases {
		deps, err := NewTranscriptionDeps("k", WithModelName(tc.model), WithSpeechReview(tc.review))
		if err != nil {
			t.Fatal(err)
		}
		specs := deps.ResolveCandidateSpecs()
		if deps.UseJudgePipeline != tc.wantJudge || len(specs) != tc.wantSpecs || specs[0].ModelName != tc.model || specs[0].Kind != tc.wantKind {
			t.Errorf("%s review=%v: judge=%v specs=%+v", tc.model, tc.review, deps.UseJudgePipeline, specs)
		}
		if tc.wantSpecs == 2 && specs[1].ModelName != "gemini-3.5-flash-lite" {
			t.Errorf("%s: second candidate = %s, want gemini-3.5-flash-lite", tc.model, specs[1].ModelName)
		}
		wantGemini := tc.model == DefaultTranscriptionModel || tc.review
		if deps.NeedsGeminiKey() != wantGemini {
			t.Errorf("%s review=%v: NeedsGeminiKey = %v", tc.model, tc.review, deps.NeedsGeminiKey())
		}
		deps.Cleanup()
	}
}

func TestTranscriptionModeDefaults(t *testing.T) {
	verbatim, err := NewTranscriptionDeps("test")
	if err != nil {
		t.Fatal(err)
	}
	defer verbatim.Cleanup()
	if verbatim.TranscriptionMode != TranscriptionModeVerbatim || verbatim.ChunkDurationMS != TranscribeDefaultChunkDurationMS || verbatim.ChunkOverlapMS != 5000 {
		t.Fatalf("verbatim defaults = %s %d %d", verbatim.TranscriptionMode, verbatim.ChunkDurationMS, verbatim.ChunkOverlapMS)
	}
	replaced, err := NewTranscriptionDeps("test", WithModelName("gemini-3.5-transcribe"))
	if err != nil {
		t.Fatal(err)
	}
	defer replaced.Cleanup()
	if replaced.ModelName != DefaultTranscriptionModel || replaced.ChunkDurationMS != TranscribeDefaultChunkDurationMS {
		t.Fatalf("replaced model = %s %d", replaced.ModelName, replaced.ChunkDurationMS)
	}
	smart, err := NewTranscriptionDeps("test", WithTranscriptionMode("smart"), WithChunkOverlapMS(5000))
	if err != nil {
		t.Fatal(err)
	}
	defer smart.Cleanup()
	// Smart text has no timing to deduplicate overlapping audio.
	if smart.TranscriptionMode != TranscriptionModeSmart || smart.ChunkDurationMS != SmartDefaultChunkDurationMS || smart.ChunkOverlapMS != 0 {
		t.Fatalf("smart defaults = %s %d %d", smart.TranscriptionMode, smart.ChunkDurationMS, smart.ChunkOverlapMS)
	}
	if smart.UseJudgePipeline {
		t.Fatal("smart mode must take the direct path")
	}
}

func TestArgonIsNoLongerAccepted(t *testing.T) {
	deps, err := NewTranscriptionDeps("test", WithModelName("gemini-4-argon"))
	if err == nil {
		deps.Cleanup()
		t.Fatal("gemini-4-argon was accepted")
	}
}

func TestReplacedModelNamesStillWork(t *testing.T) {
	for old, want := range map[string]string{
		"gemini-3.8-flash": "gemini-4-hydrogen",
		"MAI-Transcribe-2": MicrosoftTranscriptionModel,
	} {
		deps, err := NewTranscriptionDeps("test", WithModelName(old))
		if err != nil {
			t.Fatalf("%s: %v", old, err)
		}
		if deps.ModelName != want {
			t.Errorf("%s resolved to %s, want %s", old, deps.ModelName, want)
		}
		deps.Cleanup()
	}
}

func TestOpenRouterModels(t *testing.T) {
	t.Setenv("OPENROUTER_API_KEY", "from-env")
	timed, err := NewTranscriptionDeps("", WithModelName(OpenRouterMicrosoftModel), WithTempDir(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	if timed.OpenRouterAPIKey != "from-env" || timed.NeedsGeminiKey() || timed.UseJudgePipeline || timed.CandidateStrategy != "single_speech" ||
		timed.ChunkDurationMS != DefaultChunkDurationMS || timed.ChunkOverlapMS == 0 {
		t.Fatalf("timed OpenRouter deps = %+v", timed)
	}
	reviewed, err := NewTranscriptionDeps("gemini", WithModelName(OpenRouterMicrosoftModel), WithSpeechReview(true), WithTempDir(t.TempDir()))
	if err != nil || !reviewed.UseJudgePipeline || !reviewed.NeedsGeminiKey() {
		t.Fatalf("reviewed OpenRouter deps = %+v, %v", reviewed, err)
	}
	for _, model := range []string{OpenRouterGeminiModel, OpenRouterMetaModel} {
		text, err := NewTranscriptionDeps("", WithModelName(model), WithOpenRouterAPIKey(" given "), WithTempDir(t.TempDir()))
		if err != nil {
			t.Fatal(err)
		}
		// Untimed text cannot be deduplicated across overlapping chunks.
		if text.OpenRouterAPIKey != "given" || text.ChunkOverlapMS != 0 || text.ChunkDurationMS != OpenRouterTextChunkDurationMS {
			t.Fatalf("%s deps = %+v", model, text)
		}
		if _, err := NewTranscriptionDeps("gemini", WithModelName(model), WithSpeechReview(true), WithTempDir(t.TempDir())); err == nil {
			t.Fatalf("%s accepted speech review without timing", model)
		}
	}
	if _, err := NewTranscriptionDeps("", WithModelName(OpenRouterMicrosoftModel), WithChunkDurationMS(900000), WithTempDir(t.TempDir())); err == nil {
		t.Fatal("accepted a chunk above the OpenRouter upload cap")
	}
	if _, err := NewTranscriptionDeps("", WithModelName("openai/whisper-1"), WithTempDir(t.TempDir())); err == nil {
		t.Fatal("accepted an OpenRouter model outside the allow-list")
	}
}
