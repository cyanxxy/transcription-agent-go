// Command transcriber-cli runs the pipeline on a single audio file and writes
// the result to stdout (or to disk if -o is given).
//
// Example:
//
//	transcriber-cli auth set gemini
//	transcriber-cli meeting.m4a -o meeting.srt        # format from the extension
//	transcriber-cli meeting.m4a -format docx -o notes.docx
//
// SIGINT/SIGTERM cancel the in-flight transcription cleanly; a second one
// quits at once. Structured logs
// go to stderr (set LOG_FORMAT=text for a friendlier console view).
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/agents"
	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/export"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
	"github.com/cyanxxy/transcription-agent-go/internal/obs"
	"github.com/cyanxxy/transcription-agent-go/internal/skills"
	"github.com/cyanxxy/transcription-agent-go/internal/workflow"
)

// envDefault returns the env var value for key, or def when unset/empty.
func envDefault(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

// skillRoots returns the ordered skill search roots: the explicit/project dir
// first, then a user-global config dir.
func skillRoots(dir string) []string {
	roots := []string{}
	if strings.TrimSpace(dir) != "" {
		roots = append(roots, dir)
	}
	if cfg, err := os.UserConfigDir(); err == nil {
		roots = append(roots, filepath.Join(cfg, "transcriber", "skills"))
	}
	return roots
}

// build-time variable; override with -ldflags "-X main.version=..."
var version = "dev"

type cliOptions struct {
	model            string
	judgeModel       string
	strategy         string
	serviceTier      string
	thinking         string
	judgeThinking    string
	useJudge         bool
	speechReview     bool
	mode             string
	autoFormat       bool
	removeFillers    bool
	chunkStrategy    string
	chunkDuration    int
	chunkOverlap     int
	chunkConcurrency int
	maxFileSizeMB    int
	agentMaxTokens   int
	maxRunTime       time.Duration
	skillRouter      bool
}

func transcriptionOptions(o cliOptions) []config.TranscriptionOption {
	return []config.TranscriptionOption{
		config.WithModelName(o.model),
		config.WithJudgeModelName(o.judgeModel),
		config.WithCandidateStrategy(o.strategy),
		config.WithServiceTier(o.serviceTier),
		config.WithThinkingLevels(o.thinking, o.judgeThinking),
		config.WithUseJudgePipeline(o.useJudge),
		config.WithSpeechReview(o.speechReview),
		config.WithTranscriptionMode(o.mode),
		config.WithAutoFormat(o.autoFormat),
		config.WithRemoveFillers(o.removeFillers),
		config.WithChunkStrategy(o.chunkStrategy),
		config.WithChunkDurationMS(o.chunkDuration),
		config.WithChunkOverlapMS(o.chunkOverlap),
		config.WithChunkConcurrency(o.chunkConcurrency),
		config.WithMaxFileSizeMB(o.maxFileSizeMB),
		config.WithAgentMaxTokens(o.agentMaxTokens),
		config.WithAgentMaxWallTimeSeconds(int(o.maxRunTime / time.Second)),
		config.WithUseSkillRouter(o.skillRouter),
	}
}

// Exit codes: 1 for a failed run, 2 for a usage error, 130 when interrupted.
const (
	exitFailure     = 1
	exitUsage       = 2
	exitInterrupted = 130
)

// usageError marks a mistake in the command line. printed is set when the
// flag package has already reported it.
type usageError struct {
	msg     string
	printed bool
}

func (e *usageError) Error() string { return e.msg }

func usagef(format string, args ...any) error {
	return &usageError{msg: fmt.Sprintf(format, args...)}
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	go func() {
		// After the first signal, restore the default handler so a second
		// Ctrl-C ends the process even if cleanup hangs.
		<-ctx.Done()
		stop()
		fmt.Fprintln(os.Stderr, "\nstopping (press Ctrl-C again to quit now)")
	}()
	err := run(ctx, os.Args[1:], os.Stdout, os.Stderr)
	os.Exit(exitCode(ctx, err, os.Stderr))
}

// exitCode reports err on stderr and returns the process exit code.
func exitCode(ctx context.Context, err error, stderr io.Writer) int {
	var usage *usageError
	switch {
	case err == nil || errors.Is(err, flag.ErrHelp):
		return 0
	case ctx.Err() != nil:
		fmt.Fprintln(stderr, "interrupted")
		return exitInterrupted
	case errors.As(err, &usage):
		if !usage.printed {
			fmt.Fprintln(stderr, "error:", err)
			fmt.Fprintln(stderr, "Run 'transcriber-cli -h' for usage.")
		}
		return exitUsage
	default:
		fmt.Fprintln(stderr, "error:", err)
		return exitFailure
	}
}

// cliParams is the parsed command line of a transcription run.
type cliParams struct {
	cliOptions
	apiKey             string
	input              string
	output             string
	exportInfo         export.Info
	timestamps         bool
	topic              string
	speakers           string
	terms              string
	keywords           string
	languageHints      string
	languageCodes      []string
	customInstructions string
	expectedFormat     string
	parakeet           string
	skillsDir          string
	showVersion        bool
}

func printUsage(w io.Writer, fs *flag.FlagSet) {
	fmt.Fprint(w, `Usage:
  transcriber-cli [options] <audio file>
  transcriber-cli auth status | auth set <provider> | auth remove <provider>
  transcriber-cli version

Examples:
  transcriber-cli meeting.m4a -o meeting.srt
  transcriber-cli memo.m4a -o memo.md -mode smart

Options:
`)
	fs.SetOutput(w)
	fs.PrintDefaults()
}

// parseArgs parses a transcription command line. Options may come before or
// after the audio file. It reads no credentials and touches no files.
func parseArgs(args []string, stderr io.Writer) (*cliParams, error) {
	p := &cliParams{}
	var format, languageCodes string
	fs := flag.NewFlagSet("transcriber-cli", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() { printUsage(stderr, fs) }
	// The key has no flag default: defaults are printed by -h.
	fs.StringVar(&p.apiKey, "api-key", "", "Gemini API key (default: GEMINI_API_KEY, then saved credentials)")
	fs.StringVar(&p.input, "i", "", "Audio file path (or pass it as the argument)")
	fs.StringVar(&p.output, "o", "", "Output file path (default stdout)")
	fs.StringVar(&format, "format", "", "Output format: txt, md, docx, srt, vtt, csv, json (default: from the -o extension, else txt)")
	fs.BoolVar(&p.timestamps, "timestamps", true, "Include timestamps in txt, md, and docx output")
	fs.StringVar(&p.model, "model", config.DefaultTranscriptionModel, "Transcription model (Gemini, Muse Voice Transcribe, MAI-Transcribe-2.5, or an OpenRouter slug such as microsoft/mai-transcribe-2.5)")
	fs.StringVar(&p.mode, "mode", config.TranscriptionModeVerbatim, "Gemini Transcribe mode: verbatim (literal words, speakers, word timing) or smart (cleaned, formatted text without speakers or timing)")
	fs.StringVar(&p.judgeModel, "judge-model", config.DefaultJudgeModel, "Gemini model that reviews the transcript")
	fs.StringVar(&p.strategy, "strategy", "dual_gemini", "Which models the review agent may ask for a second opinion")
	fs.StringVar(&p.serviceTier, "service-tier", "", "Gemini service tier: standard, flex, priority")
	fs.StringVar(&p.thinking, "thinking", "high", "Transcription thinking level")
	fs.StringVar(&p.judgeThinking, "judge-thinking", "high", "Review model thinking level")
	fs.StringVar(&p.topic, "topic", "", "Optional topic")
	fs.StringVar(&p.speakers, "speakers", "", "Optional speakers (comma-separated)")
	fs.StringVar(&p.terms, "terms", "", "Optional technical terms (comma-separated)")
	fs.StringVar(&p.keywords, "keywords", "", "Optional verification keywords (comma-separated)")
	fs.StringVar(&p.languageHints, "language-hints", "", "Optional language or accent hints")
	fs.StringVar(&languageCodes, "language-codes", "", "Optional comma-separated BCP-47 language codes, e.g. en-US,nl-NL (sent to Gemini Transcribe; a single code forces the MAI-Transcribe language)")
	fs.StringVar(&p.customInstructions, "instructions", "", "Optional custom instructions")
	fs.StringVar(&p.expectedFormat, "expected-format", "", "Optional expected format: meeting, interview, lecture, podcast, legal, medical, technical")
	fs.BoolVar(&p.useJudge, "judge", true, "Have a review agent check the transcript of a general-purpose Gemini model")
	fs.BoolVar(&p.speechReview, "speech-review", false, "Have the review agent check a speech model's transcript; needs a Gemini key")
	fs.BoolVar(&p.autoFormat, "auto-format", true, "Enable auto-formatting")
	fs.BoolVar(&p.removeFillers, "remove-fillers", false, "Remove filler words")
	fs.StringVar(&p.parakeet, "parakeet-cmd", os.Getenv("TRANSCRIBER_PARAKEET_CMD"), "Optional Parakeet sidecar command")
	fs.StringVar(&p.chunkStrategy, "chunk-strategy", "adaptive", "Chunk planner: adaptive or fixed")
	fs.IntVar(&p.chunkDuration, "chunk-duration-ms", 0, "Chunk duration (ms); 0 uses the model default")
	fs.IntVar(&p.chunkOverlap, "chunk-overlap-ms", 5000, "Chunk overlap (ms)")
	fs.IntVar(&p.chunkConcurrency, "chunk-concurrency", 3, "Maximum sections transcribed at the same time")
	fs.IntVar(&p.maxFileSizeMB, "max-file-size-mb", 200, "Maximum input audio size in MiB")
	fs.IntVar(&p.agentMaxTokens, "agent-max-tokens", 1_000_000, "Maximum total model tokens per run")
	fs.DurationVar(&p.maxRunTime, "max-run-time", 2*time.Hour, "Maximum wall-clock time per run")
	fs.StringVar(&p.skillsDir, "skills-dir", envDefault("SKILLS_DIR", ".skills"), "Directory of skill packs (SKILL.md folders)")
	fs.BoolVar(&p.skillRouter, "skill-router", false, "Let the model auto-select a format skill when no expected-format is given")
	fs.BoolVar(&p.showVersion, "version", false, "Print version and exit")

	// The flag package stops at the first non-flag argument; keep parsing
	// after it so options placed behind the audio file are not dropped.
	var positional []string
	for rest := args; ; {
		if err := fs.Parse(rest); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				return nil, err
			}
			return nil, &usageError{msg: err.Error(), printed: true}
		}
		if fs.NArg() == 0 {
			break
		}
		if consumed := len(rest) - fs.NArg(); consumed > 0 && rest[consumed-1] == "--" {
			positional = append(positional, fs.Args()...)
			break
		}
		positional = append(positional, fs.Arg(0))
		rest = fs.Args()[1:]
	}
	if p.showVersion {
		return p, nil
	}
	// Resolve retired names first: the model decides which keys a run needs.
	p.model = config.NormalizeGeminiModelName(p.model)
	if strings.TrimSpace(p.input) == "" && len(positional) > 0 {
		p.input, positional = positional[0], positional[1:]
	}
	if len(positional) > 0 {
		return nil, usagef("unexpected argument %q: one audio file per run", positional[0])
	}
	if strings.TrimSpace(p.input) == "" {
		return nil, usagef("no audio file given")
	}

	if format == "" {
		format = "txt"
		if info, err := export.Lookup(filepath.Ext(p.output)); p.output != "" && err == nil {
			format = string(info.Format)
		}
	}
	var err error
	if p.exportInfo, err = export.Lookup(format); err != nil {
		return nil, usagef("-format: %v", err)
	}
	if p.exportInfo.Binary && p.output == "" {
		return nil, usagef("-format %s writes a binary file; set -o", p.exportInfo.Format)
	}
	if strings.EqualFold(strings.TrimSpace(p.mode), config.TranscriptionModeSmart) && export.NeedsTiming(p.exportInfo.Format) {
		return nil, usagef("-mode smart has no timing for %s output; use txt, md, docx, csv, or json", p.exportInfo.Format)
	}
	if model, ok := config.OpenRouterModels[p.model]; ok && !model.Timed && export.NeedsTiming(p.exportInfo.Format) {
		return nil, usagef("%s returns text without timing through OpenRouter, which %s output needs; use txt, md, docx, csv, or json", p.model, p.exportInfo.Format)
	}
	if p.languageCodes, err = models.ParseLanguageCodes(languageCodes); err != nil {
		return nil, usagef("-language-codes: %v", err)
	}
	return p, nil
}

// checkOutputWritable fails before the run when path cannot be written, so a
// finished transcription is not lost to a mistyped output path. It does not
// alter an existing file.
func checkOutputWritable(path string) error {
	if _, err := os.Stat(path); err == nil {
		f, err := os.OpenFile(path, os.O_WRONLY, 0)
		if err != nil {
			return err
		}
		return f.Close()
	}
	dir := filepath.Dir(path)
	if info, err := os.Stat(dir); err != nil || !info.IsDir() {
		return fmt.Errorf("directory %s does not exist", dir)
	}
	probe, err := os.CreateTemp(dir, ".transcriber-*")
	if err != nil {
		return fmt.Errorf("directory %s is not writable", dir)
	}
	// Close before removing: Windows cannot remove an open file.
	_ = probe.Close()
	return os.Remove(probe.Name())
}

func writeOutput(path string, content []byte, stdout io.Writer) error {
	if path == "" {
		_, err := stdout.Write(content)
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create output: %w", err)
	}
	if _, err := f.Write(content); err != nil {
		_ = f.Close()
		return fmt.Errorf("write output: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("write output: %w", err)
	}
	return nil
}

func splitList(raw string) []string {
	var out []string
	for _, s := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(s); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	if len(args) > 0 {
		switch args[0] {
		case "auth":
			return runAuth(args[1:])
		case "version":
			fmt.Fprintln(stdout, version)
			return nil
		case "help":
			args = []string{"-h"}
		}
	}
	if len(args) == 0 {
		_, _ = parseArgs([]string{"-h"}, stderr)
		return &usageError{printed: true}
	}
	p, err := parseArgs(args, stderr)
	if err != nil {
		return err
	}
	if p.showVersion {
		fmt.Fprintln(stdout, version)
		return nil
	}

	info, err := os.Stat(p.input)
	if err != nil {
		return fmt.Errorf("audio file: %w", err)
	}
	if info.IsDir() {
		return fmt.Errorf("audio file: %s is a directory", p.input)
	}
	if p.output != "" {
		if err := checkOutputWritable(p.output); err != nil {
			return fmt.Errorf("output file: %w", err)
		}
	}

	if strings.TrimSpace(p.apiKey) == "" {
		p.apiKey = os.Getenv("GEMINI_API_KEY")
	}
	needsGemini := !config.IsExternalSpeechModel(p.model) || p.speechReview
	if err := applyStoredCredentials(p.model, &p.apiKey, needsGemini); err != nil {
		return err
	}
	if strings.TrimSpace(p.apiKey) == "" && needsGemini {
		return errors.New("missing Gemini API key (run 'transcriber-cli auth set gemini', pass -api-key, or set GEMINI_API_KEY)")
	}

	// Logging defaults to text in the CLI so output is friendly. Set
	// LOG_FORMAT=json to switch.
	logCfg := obs.DefaultConfig()
	if os.Getenv("LOG_FORMAT") == "" {
		logCfg.Format = obs.FormatText
	}
	logger := obs.NewLogger(logCfg)
	obs.Install(logger)

	wfl, err := workflow.New(p.apiKey, transcriptionOptions(p.cliOptions)...)
	if err != nil {
		return err
	}
	defer func() { _ = wfl.Deps.Cleanup() }()
	limitMB := wfl.Deps.Transcription.MaxFileSizeMB
	if info.Size() > int64(limitMB)<<20 {
		return fmt.Errorf("audio exceeds the %d MiB CLI limit", limitMB)
	}
	if p.parakeet != "" {
		if sidecar, _ := agents.ParakeetFromDeps(wfl.Deps.Transcription, p.parakeet); sidecar != nil {
			wfl.WithParakeet(sidecar)
		}
	}
	if reg, lerr := skills.Load(skillRoots(p.skillsDir)...); reg != nil {
		if lerr != nil {
			logger.Warn("some skills failed to load", slog.String("error", lerr.Error()))
		}
		wfl.WithSkills(reg)
	}

	userCtx := &models.TranscriptContext{
		Topic:              p.topic,
		CustomInstructions: p.customInstructions,
		ExpectedFormat:     p.expectedFormat,
		LanguageHints:      p.languageHints,
		LanguageCodes:      p.languageCodes,
		SpeakerNames:       splitList(p.speakers),
		TechnicalTerms:     splitList(p.terms),
		Keywords:           splitList(p.keywords),
	}
	if userCtx.Topic == "" && userCtx.CustomInstructions == "" && userCtx.ExpectedFormat == "" &&
		userCtx.LanguageHints == "" && len(userCtx.LanguageCodes) == 0 && len(userCtx.SpeakerNames) == 0 && len(userCtx.TechnicalTerms) == 0 && len(userCtx.Keywords) == 0 {
		userCtx = nil
	}

	ctx = obs.WithLogger(ctx, logger)

	progress := func(stage string, fraction float64) {
		logger.Info("progress", slog.String("stage", stage), slog.Float64("fraction", fraction))
	}

	result, err := wfl.Transcribe(ctx, workflow.TranscribeInput{
		FilePath:    p.input,
		Filename:    transcriptFilename(p.input),
		Progress:    progress,
		UserContext: userCtx,
	})
	if err != nil {
		return err
	}

	exportOpts := export.DefaultOptions()
	exportOpts.IncludeTimestamps = p.timestamps
	exportOpts.Title = strings.TrimSuffix(transcriptFilename(p.input), filepath.Ext(p.input))
	rendered, err := export.Render(result, p.exportInfo.Format, exportOpts)
	if err != nil {
		return err
	}
	return writeOutput(p.output, rendered, stdout)
}

// transcriptFilename strips host-specific directory information before the
// input name is persisted in transcript metadata.
func transcriptFilename(inputPath string) string {
	return filepath.Base(inputPath)
}
