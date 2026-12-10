package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
)

func TestTranscriptFilenameOmitsLocalDirectory(t *testing.T) {
	input := filepath.Join(string(filepath.Separator), "Users", "alice", "Private Meetings", "planning.m4a")
	if got, want := transcriptFilename(input), "planning.m4a"; got != want {
		t.Fatalf("transcriptFilename(%q) = %q, want %q", input, got, want)
	}
}

func TestTranscriptFilenamePreservesRelativeBasename(t *testing.T) {
	if got, want := transcriptFilename("recording.wav"), "recording.wav"; got != want {
		t.Fatalf("transcriptFilename(recording.wav) = %q, want %q", got, want)
	}
}

func TestTranscriptionOptionsWireRunBudgets(t *testing.T) {
	opts := transcriptionOptions(cliOptions{
		model:            "gemini-4-hydrogen",
		judgeModel:       "gemini-3.5-flash-lite",
		strategy:         "single_gemini",
		thinking:         "high",
		judgeThinking:    "medium",
		chunkStrategy:    "adaptive",
		chunkDuration:    120_000,
		chunkOverlap:     5_000,
		chunkConcurrency: 3,
		maxFileSizeMB:    200,
		agentMaxTokens:   1_500_000,
		maxRunTime:       2 * time.Hour,
	})
	deps, err := config.NewTranscriptionDeps("test", opts...)
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()

	if deps.AgentMaxTokens != 1_500_000 {
		t.Fatalf("AgentMaxTokens = %d, want 1500000", deps.AgentMaxTokens)
	}
	if deps.AgentMaxWallTimeSeconds != 7200 {
		t.Fatalf("AgentMaxWallTimeSeconds = %d, want 7200", deps.AgentMaxWallTimeSeconds)
	}
}

func TestHelpDoesNotPrintAPIKey(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "secret-key-value")
	var stdout, stderr bytes.Buffer
	err := run(context.Background(), []string{"-h"}, &stdout, &stderr)
	if !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("run(-h) error = %v, want flag.ErrHelp", err)
	}
	if got := exitCode(context.Background(), err, &stderr); got != 0 {
		t.Fatalf("exit code = %d, want 0", got)
	}
	help := stdout.String() + stderr.String()
	if !strings.Contains(help, "-api-key") {
		t.Fatalf("help does not list options:\n%s", help)
	}
	if strings.Contains(help, "secret-key-value") {
		t.Fatal("help output contains the API key")
	}
}

func TestNoArgumentsPrintsUsage(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run(context.Background(), nil, &stdout, &stderr)
	if got := exitCode(context.Background(), err, &stderr); got != exitUsage {
		t.Fatalf("exit code = %d, want %d", got, exitUsage)
	}
	if !strings.Contains(stderr.String(), "Usage:") {
		t.Fatalf("stderr = %q, want usage", stderr.String())
	}
}

func TestVersionNeedsNoCredentials(t *testing.T) {
	for _, arg := range []string{"version", "-version"} {
		var stdout, stderr bytes.Buffer
		if err := run(context.Background(), []string{arg}, &stdout, &stderr); err != nil {
			t.Fatalf("run(%s): %v", arg, err)
		}
		if got := strings.TrimSpace(stdout.String()); got != version {
			t.Fatalf("run(%s) printed %q, want %q", arg, got, version)
		}
	}
}

func TestParseArgsAcceptsOptionsAroundTheAudioFile(t *testing.T) {
	cases := map[string][]string{
		"flag input":       {"-i", "meeting.m4a", "-o", "out.srt", "-speakers", "Ann,Bob"},
		"file first":       {"meeting.m4a", "-o", "out.srt", "-speakers", "Ann,Bob"},
		"file in between":  {"-o", "out.srt", "meeting.m4a", "-speakers", "Ann,Bob"},
		"file last":        {"-o", "out.srt", "-speakers", "Ann,Bob", "meeting.m4a"},
		"after terminator": {"-o", "out.srt", "-speakers", "Ann,Bob", "--", "meeting.m4a"},
	}
	for name, args := range cases {
		t.Run(name, func(t *testing.T) {
			p, err := parseArgs(args, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			if p.input != "meeting.m4a" || p.output != "out.srt" || p.speakers != "Ann,Bob" {
				t.Fatalf("input=%q output=%q speakers=%q", p.input, p.output, p.speakers)
			}
			if p.exportInfo.Format != "srt" {
				t.Fatalf("format = %q, want srt from the -o extension", p.exportInfo.Format)
			}
		})
	}
}

func TestParseArgsRejectsBadCommandLines(t *testing.T) {
	cases := map[string]struct {
		args []string
		want string
	}{
		"two files":        {[]string{"a.m4a", "b.m4a"}, `unexpected argument "b.m4a"`},
		"file and -i":      {[]string{"-i", "a.m4a", "extra", "-o", "out.srt"}, `unexpected argument "extra"`},
		"no file":          {[]string{"-o", "out.srt"}, "no audio file given"},
		"unknown format":   {[]string{"a.m4a", "-format", "pdf"}, "unsupported export format"},
		"binary to stdout": {[]string{"a.m4a", "-format", "docx"}, "set -o"},
		"smart with srt":   {[]string{"a.m4a", "-mode", "smart", "-o", "a.srt"}, "no timing"},
		"unknown flag":     {[]string{"a.m4a", "-nope"}, "flag provided but not defined"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := parseArgs(tc.args, io.Discard)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want it to contain %q", err, tc.want)
			}
			if got := exitCode(context.Background(), err, io.Discard); got != exitUsage {
				t.Fatalf("exit code = %d, want %d", got, exitUsage)
			}
		})
	}
}

func TestParseArgsFormatFlagBeatsExtension(t *testing.T) {
	p, err := parseArgs([]string{"a.m4a", "-o", "notes.txt", "-format", "md"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if p.exportInfo.Format != "md" {
		t.Fatalf("format = %q, want md", p.exportInfo.Format)
	}
}

// An unwritable output path must fail before any key is read or provider
// called, not after the transcription has been paid for.
func TestRunChecksPathsBeforeTranscribing(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	t.Setenv("TRANSCRIBER_CREDENTIALS_FILE", filepath.Join(t.TempDir(), "credentials.json"))
	dir := t.TempDir()
	audio := filepath.Join(dir, "a.m4a")
	if err := os.WriteFile(audio, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	existing := filepath.Join(dir, "keep.txt")
	if err := os.WriteFile(existing, []byte("keep me"), 0o600); err != nil {
		t.Fatal(err)
	}

	err := run(context.Background(), []string{filepath.Join(dir, "missing.m4a")}, io.Discard, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "audio file") {
		t.Fatalf("missing input: error = %v", err)
	}
	err = run(context.Background(), []string{audio, "-o", filepath.Join(dir, "no-such-dir", "out.txt")}, io.Discard, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "output file") {
		t.Fatalf("bad output dir: error = %v", err)
	}
	// A good output path gets as far as the key check and leaves files alone.
	err = run(context.Background(), []string{audio, "-o", existing}, io.Discard, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "missing Gemini API key") {
		t.Fatalf("good paths: error = %v", err)
	}
	if content, _ := os.ReadFile(existing); string(content) != "keep me" {
		t.Fatalf("existing output was altered: %q", content)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 {
		t.Fatalf("output check left files behind: %v", entries)
	}
}

func TestWriteOutput(t *testing.T) {
	var stdout bytes.Buffer
	if err := writeOutput("", []byte("hello"), &stdout); err != nil || stdout.String() != "hello" {
		t.Fatalf("stdout = %q, err = %v", stdout.String(), err)
	}
	path := filepath.Join(t.TempDir(), "out.txt")
	if err := writeOutput(path, []byte("hello"), &stdout); err != nil {
		t.Fatal(err)
	}
	if content, _ := os.ReadFile(path); string(content) != "hello" {
		t.Fatalf("file = %q", content)
	}
}

func TestExitCodeWhenInterrupted(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if got := exitCode(ctx, context.Canceled, io.Discard); got != exitInterrupted {
		t.Fatalf("exit code = %d, want %d", got, exitInterrupted)
	}
	if got := exitCode(context.Background(), errors.New("boom"), io.Discard); got != exitFailure {
		t.Fatalf("exit code = %d, want %d", got, exitFailure)
	}
}

// A retired Microsoft model name must still count as a speech model, so the
// run does not ask for a Gemini key.
func TestParseArgsResolvesReplacedModelNames(t *testing.T) {
	p, err := parseArgs([]string{"a.m4a", "-model", "MAI-Transcribe-2"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if p.model != config.MicrosoftTranscriptionModel || !config.IsExternalSpeechModel(p.model) {
		t.Fatalf("model = %q", p.model)
	}
}
