// Package audio handles audio file inspection and chunking.
//
// It shells out to ffprobe/ffmpeg, which the Python sibling uses through
// pydub. That dependency is intentional — re-implementing audio decoding in
// pure Go would dwarf the rest of the project and offer nothing in return.
package audio

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

// MaxPlannedChunks is the most chunks one recording may be split into.
const MaxPlannedChunks = 10000

// Probe captures the bits of metadata we care about.
type Probe struct {
	Path       string
	Format     models.AudioFormat
	DurationMS int
	SizeBytes  int64
	SampleRate int
	Channels   int
}

// ffprobeOutput matches the subset of ffprobe JSON we read.
type ffprobeOutput struct {
	Format struct {
		Duration string `json:"duration"`
		Size     string `json:"size"`
	} `json:"format"`
	Streams []struct {
		CodecType  string `json:"codec_type"`
		SampleRate string `json:"sample_rate"`
		Channels   int    `json:"channels"`
	} `json:"streams"`
}

// ProbeFile runs ffprobe to extract duration and audio characteristics.
func ProbeFile(ctx context.Context, path string) (*Probe, error) {
	fileInfo, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("stat audio: %w", err)
	}
	if fileInfo.IsDir() {
		return nil, errors.New("audio path is a directory")
	}
	cmd := exec.CommandContext(ctx, "ffprobe",
		"-v", "error",
		"-print_format", "json",
		"-show_format",
		"-show_streams",
		path,
	)
	output, err := cmd.Output()
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return nil, fmt.Errorf("ffprobe: %s", strings.TrimSpace(string(ee.Stderr)))
		}
		return nil, fmt.Errorf("ffprobe: %w", err)
	}
	var data ffprobeOutput
	if err := json.Unmarshal(output, &data); err != nil {
		return nil, fmt.Errorf("decode ffprobe output: %w", err)
	}

	duration, err := strconv.ParseFloat(data.Format.Duration, 64)
	if err != nil || duration <= 0 {
		return nil, fmt.Errorf("ffprobe returned invalid duration %q", data.Format.Duration)
	}
	probe := &Probe{
		Path:       path,
		DurationMS: int(duration * 1000),
		SizeBytes:  fileInfo.Size(),
	}
	ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(path), "."))
	probe.Format = models.AudioFormat(ext)
	audioFound := false
	for _, stream := range data.Streams {
		if stream.CodecType != "audio" {
			continue
		}
		audioFound = true
		if rate, err := strconv.Atoi(stream.SampleRate); err == nil {
			probe.SampleRate = rate
		}
		probe.Channels = stream.Channels
		break
	}
	if !audioFound {
		return nil, errors.New("ffprobe found no audio stream")
	}
	return probe, nil
}

// Validate checks size and extension before running ffprobe.
func Validate(ctx context.Context, path, originalName string, maxMB int) error {
	ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(originalName), "."))
	if !models.IsSupportedFormat(ext) {
		return fmt.Errorf("unsupported file format: %s", ext)
	}
	info, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("validate audio: %w", err)
	}
	if info.Size() > int64(maxMB)*1024*1024 {
		mb := float64(info.Size()) / (1024.0 * 1024.0)
		return fmt.Errorf("file size (%.1fMB) exceeds limit (%dMB)", mb, maxMB)
	}
	probe, err := ProbeFile(ctx, path)
	if err != nil {
		return fmt.Errorf("validate audio: %w", err)
	}
	if probe.SizeBytes > int64(maxMB)*1024*1024 {
		mb := float64(probe.SizeBytes) / (1024.0 * 1024.0)
		return fmt.Errorf("file size (%.1fMB) exceeds limit (%dMB)", mb, maxMB)
	}
	return nil
}

// Chunk describes a piece of audio extracted from the source.
type Chunk struct {
	Path       string
	Index      int
	StartMS    int
	EndMS      int
	DurationMS int
	OverlapMS  int

	// BoundaryType describes how this chunk's end boundary was chosen.
	// For the final chunk this is "final".
	BoundaryType       string
	BoundaryConfidence float64
}

// Chunk strategies and the kinds of boundary a chunk can end on.
const (
	ChunkStrategyFixed    = "fixed"
	ChunkStrategyAdaptive = "adaptive"

	BoundaryFixed   = "fixed"
	BoundarySilence = "silence"
	BoundaryFinal   = "final"
)

// SilenceSpan is one quiet region detected in source audio.
type SilenceSpan struct {
	StartMS int
	EndMS   int
}

// ChunkPlanOptions controls fixed or adaptive chunk planning.
type ChunkPlanOptions struct {
	DurationMS   int
	OverlapMS    int
	Strategy     string
	SilenceSpans []SilenceSpan
}

// Analysis is the result of fully decoding the audio once.
type Analysis struct {
	// DurationMS is the decoded audio length. Unlike the container duration
	// reported by ffprobe, it is exact for VBR MP3 files without a Xing/Info
	// header, where ffprobe estimates from bitrate and can be off by minutes.
	DurationMS int
	// Silences is populated only when silence detection was requested.
	Silences []SilenceSpan
}

// Analyze decodes the first audio stream once to measure its exact duration
// and, when detectSilence is set, find quiet regions in the same pass.
func Analyze(ctx context.Context, path string, detectSilence bool) (*Analysis, error) {
	args := []string{"-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-i", path, "-vn", "-map", "0:a:0"}
	if detectSilence {
		args = append(args, "-af", "silencedetect=n=-35dB:d=0.4")
	}
	args = append(args, "-f", "null", "-", "-progress", "pipe:1")
	cmd := exec.CommandContext(ctx, "ffmpeg", args...)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	stdout, err := cmd.Output()
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, fmt.Errorf("ffmpeg decode: %s: %w", lastLines(stderr.String(), 5), err)
	}
	durationMS := parseProgressDurationMS(stdout)
	if durationMS <= 0 {
		return nil, fmt.Errorf("ffmpeg decoded no audio from %s", filepath.Base(path))
	}
	analysis := &Analysis{DurationMS: durationMS}
	if detectSilence {
		analysis.Silences = ParseSilenceDetectOutput([]byte(stderr.String()))
	}
	return analysis, nil
}

var progressTimeRE = regexp.MustCompile(`(?m)^out_time_us=(\d+)\s*$`)

// parseProgressDurationMS returns the largest out_time_us reported by
// `ffmpeg -progress`, which after a full decode is the stream's end time.
func parseProgressDurationMS(progress []byte) int {
	maxUS := int64(0)
	for _, match := range progressTimeRE.FindAllSubmatch(progress, -1) {
		if us, err := strconv.ParseInt(string(match[1]), 10, 64); err == nil && us > maxUS {
			maxUS = us
		}
	}
	return int(maxUS / 1000)
}

func lastLines(s string, n int) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

// Chunkify splits the audio at `path` into overlapping chunks written under
// dstDir. It produces 16 kHz mono wav files.
func Chunkify(ctx context.Context, path, dstDir string, durationMS, overlapMS int) ([]Chunk, error) {
	return chunkify(ctx, path, dstDir, durationMS, overlapMS, ChunkStrategyFixed)
}

// ChunkifyAdaptive splits audio using silence-aware boundaries when ffmpeg can
// find useful quiet regions. It falls back to fixed windows when no suitable
// silence is near a target boundary.
func ChunkifyAdaptive(ctx context.Context, path, dstDir string, durationMS, overlapMS int) ([]Chunk, error) {
	return chunkify(ctx, path, dstDir, durationMS, overlapMS, ChunkStrategyAdaptive)
}

func chunkify(ctx context.Context, path, dstDir string, durationMS, overlapMS int, strategy string) ([]Chunk, error) {
	analysis, err := Analyze(ctx, path, strategy == ChunkStrategyAdaptive)
	if err != nil {
		return nil, err
	}
	plan, err := PlanAdaptiveChunks(analysis.DurationMS, ChunkPlanOptions{
		DurationMS:   durationMS,
		OverlapMS:    overlapMS,
		Strategy:     strategy,
		SilenceSpans: analysis.Silences,
	})
	if err != nil {
		return nil, err
	}
	return ExtractChunks(ctx, path, dstDir, plan)
}

// ExtractChunks writes each planned chunk under dstDir as 16 kHz mono PCM WAV.
func ExtractChunks(ctx context.Context, path, dstDir string, plan []Chunk) ([]Chunk, error) {
	chunks := make([]Chunk, 0, len(plan))
	for _, planned := range plan {
		out := filepath.Join(dstDir, fmt.Sprintf("chunk_%03d.wav", planned.Index))
		if err := extractChunk(ctx, path, out, planned.StartMS, planned.DurationMS); err != nil {
			return nil, err
		}
		planned.Path = out
		chunks = append(chunks, planned)
	}
	return chunks, nil
}

// PlanAdaptiveChunks returns chunk boundaries without touching the filesystem.
// Adaptive mode tries to place boundaries at nearby silence while retaining a
// smaller overlap around clean silence cuts. Fixed mode mirrors ChunkPlanCount.
func PlanAdaptiveChunks(totalMS int, opts ChunkPlanOptions) ([]Chunk, error) {
	if totalMS <= 0 {
		return nil, errors.New("source has no duration")
	}
	durationMS := opts.DurationMS
	overlapMS := opts.OverlapMS
	if durationMS <= 0 {
		return nil, errors.New("duration_ms must be > 0")
	}
	if overlapMS < 0 {
		return nil, errors.New("overlap_ms must be >= 0")
	}
	if overlapMS >= durationMS {
		return nil, errors.New("invalid chunking parameters: overlap >= duration")
	}
	plannedCount := ChunkPlanCount(totalMS, durationMS, overlapMS)
	if plannedCount < 1 || plannedCount > MaxPlannedChunks {
		return nil, fmt.Errorf("chunk plan would create %d chunks; maximum is %d", plannedCount, MaxPlannedChunks)
	}
	strategy := opts.Strategy
	if strategy == "" {
		strategy = ChunkStrategyFixed
	}
	if totalMS <= durationMS {
		return []Chunk{{
			Index:              0,
			StartMS:            0,
			EndMS:              totalMS,
			DurationMS:         totalMS,
			OverlapMS:          0,
			BoundaryType:       BoundaryFinal,
			BoundaryConfidence: 1,
		}}, nil
	}

	var chunks []Chunk
	start := 0
	for start < totalMS {
		targetEnd := start + durationMS
		end := targetEnd
		boundaryType := BoundaryFixed
		confidence := 0.5
		if end > totalMS {
			end = totalMS
			boundaryType = BoundaryFinal
			confidence = 1
		} else if strategy == ChunkStrategyAdaptive {
			if silenceEnd, ok := chooseSilenceBoundary(start, targetEnd, totalMS, durationMS, opts.SilenceSpans); ok {
				end = silenceEnd
				boundaryType = BoundarySilence
				confidence = 0.9
			}
		}
		if len(chunks) > 0 && end <= chunks[len(chunks)-1].EndMS {
			break
		}
		idx := len(chunks)
		chunks = append(chunks, Chunk{
			Index:              idx,
			StartMS:            start,
			EndMS:              end,
			DurationMS:         end - start,
			OverlapMS:          plannedOverlap(overlapMS, boundaryType),
			BoundaryType:       boundaryType,
			BoundaryConfidence: confidence,
		})
		if end >= totalMS {
			break
		}
		start = end - plannedOverlap(overlapMS, boundaryType)
		if start < 0 {
			start = 0
		}
	}
	return chunks, nil
}

func chooseSilenceBoundary(start, targetEnd, totalMS, durationMS int, spans []SilenceSpan) (int, bool) {
	if len(spans) == 0 {
		return 0, false
	}
	window := durationMS / 8
	if window < 10000 {
		window = 10000
	}
	if window > 30000 {
		window = 30000
	}
	minChunk := durationMS / 2
	if minChunk < 30000 {
		minChunk = min(durationMS-1, 30000)
	}
	best := 0
	bestDistance := totalMS
	for _, span := range spans {
		if span.EndMS <= span.StartMS {
			continue
		}
		mid := span.StartMS + (span.EndMS-span.StartMS)/2
		if mid <= start+minChunk || mid >= totalMS {
			continue
		}
		distance := absInt(mid - targetEnd)
		if distance > window {
			continue
		}
		if best == 0 || distance < bestDistance {
			best = mid
			bestDistance = distance
		}
	}
	if best == 0 {
		return 0, false
	}
	return best, true
}

func plannedOverlap(overlapMS int, boundaryType string) int {
	if boundaryType == BoundaryFinal {
		return 0
	}
	if boundaryType != BoundarySilence {
		return overlapMS
	}
	reduced := overlapMS / 2
	if reduced < 1000 {
		reduced = min(overlapMS, 1000)
	}
	return reduced
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

var (
	// silencedetect can report a slightly negative silence_start for audio
	// that opens with silence; secondsStringToMS clamps it to zero.
	silenceStartRE = regexp.MustCompile(`silence_start:\s*(-?[0-9.]+)`)
	silenceEndRE   = regexp.MustCompile(`silence_end:\s*(-?[0-9.]+)`)
)

// DetectSilence asks ffmpeg for quiet regions that adaptive chunking can use.
func DetectSilence(ctx context.Context, path string) ([]SilenceSpan, error) {
	args := []string{
		"-hide_banner",
		"-nostats",
		"-i", path,
		"-af", "silencedetect=n=-35dB:d=0.4",
		"-f", "null",
		"-",
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", args...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg silence detection: %s: %w", strings.TrimSpace(string(output)), err)
	}
	return ParseSilenceDetectOutput(output), nil
}

// ParseSilenceDetectOutput extracts silence spans from ffmpeg silencedetect logs.
func ParseSilenceDetectOutput(output []byte) []SilenceSpan {
	lines := strings.Split(string(output), "\n")
	spans := make([]SilenceSpan, 0)
	openStart := -1
	for _, line := range lines {
		if match := silenceStartRE.FindStringSubmatch(line); match != nil {
			openStart = secondsStringToMS(match[1])
			continue
		}
		if match := silenceEndRE.FindStringSubmatch(line); match != nil && openStart >= 0 {
			end := secondsStringToMS(match[1])
			if end > openStart {
				spans = append(spans, SilenceSpan{StartMS: openStart, EndMS: end})
			}
			openStart = -1
		}
	}
	return spans
}

func secondsStringToMS(s string) int {
	value, _ := strconv.ParseFloat(s, 64)
	return max(0, int(value*1000))
}

// ExtractClip writes the part of src between startMS and startMS+durationMS
// to dst as 16 kHz mono WAV.
func ExtractClip(ctx context.Context, src, dst string, startMS, durationMS int) error {
	if startMS < 0 || durationMS <= 0 {
		return fmt.Errorf("invalid clip range: start %dms, duration %dms", startMS, durationMS)
	}
	return extractChunk(ctx, src, dst, startMS, durationMS)
}

// extractChunk shells out to ffmpeg to slice a wav segment.
func extractChunk(ctx context.Context, src, dst string, startMS, durationMS int) error {
	args := []string{
		"-hide_banner",
		"-loglevel", "error",
		"-y",
		"-ss", msToTimecode(startMS),
		"-t", msToTimecode(durationMS),
		"-i", src,
		"-vn",
		"-acodec", "pcm_s16le",
		"-ar", "16000",
		"-ac", "1",
		dst,
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", args...)
	stderr, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("ffmpeg chunk: %s: %w", strings.TrimSpace(string(stderr)), err)
	}
	// ffmpeg exits 0 when seeking past the end of the stream and writes a
	// header-only WAV. Surface that rather than uploading an empty chunk.
	dataBytes, err := wavDataBytes(dst)
	if err != nil {
		return fmt.Errorf("inspect chunk: %w", err)
	}
	if dataBytes == 0 {
		return fmt.Errorf("chunk at %ss produced no audio (planned beyond the decoded end of the source)", msToTimecode(startMS))
	}
	return nil
}

// wavDataBytes returns the size of the data chunk in a RIFF/WAVE file.
func wavDataBytes(path string) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	header := make([]byte, 12)
	if _, err := io.ReadFull(f, header); err != nil {
		return 0, fmt.Errorf("read WAV header: %w", err)
	}
	if string(header[:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return 0, errors.New("not a RIFF/WAVE file")
	}
	chunk := make([]byte, 8)
	for {
		if _, err := io.ReadFull(f, chunk); err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				return 0, nil
			}
			return 0, err
		}
		size := int64(binary.LittleEndian.Uint32(chunk[4:8]))
		if string(chunk[:4]) == "data" {
			// Streaming writers may leave the size unset; fall back to the
			// bytes actually present after the chunk header.
			if size == 0 || size == 0xFFFFFFFF {
				pos, err := f.Seek(0, io.SeekCurrent)
				if err != nil {
					return 0, err
				}
				info, err := f.Stat()
				if err != nil {
					return 0, err
				}
				return max(0, info.Size()-pos), nil
			}
			return size, nil
		}
		if _, err := f.Seek(size+size%2, io.SeekCurrent); err != nil {
			return 0, err
		}
	}
}

// silentMaxVolumeDB matches the silencedetect noise floor used for planning.
const silentMaxVolumeDB = -35.0

var maxVolumeRE = regexp.MustCompile(`max_volume:\s*(-?[0-9.]+|-inf) dB`)

// IsSilent reports whether the loudest sample in path stays below the
// silence threshold, so a chunk without speech can be told apart from a
// failed transcription.
func IsSilent(ctx context.Context, path string) (bool, error) {
	cmd := exec.CommandContext(ctx, "ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-i", path, "-vn", "-af", "volumedetect", "-f", "null", "-")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return false, fmt.Errorf("ffmpeg volumedetect: %s: %w", lastLines(string(output), 5), err)
	}
	match := maxVolumeRE.FindSubmatch(output)
	if match == nil {
		return false, errors.New("ffmpeg volumedetect reported no max_volume")
	}
	if string(match[1]) == "-inf" {
		return true, nil
	}
	db, err := strconv.ParseFloat(string(match[1]), 64)
	if err != nil {
		return false, fmt.Errorf("parse max_volume: %w", err)
	}
	return db < silentMaxVolumeDB, nil
}

func msToTimecode(ms int) string {
	if ms < 0 {
		ms = 0
	}
	secs := float64(ms) / 1000.0
	return strconv.FormatFloat(secs, 'f', 3, 64)
}

// Metadata returns AudioMetadata for the workflow result.
func Metadata(probe *Probe, filename string, needsChunking bool, chunkCount int, chunkStrategy string) models.AudioMetadata {
	return models.AudioMetadata{
		Filename:      filename,
		Duration:      float64(probe.DurationMS) / 1000.0,
		SizeMB:        float64(probe.SizeBytes) / (1024.0 * 1024.0),
		Format:        probe.Format,
		SampleRate:    probe.SampleRate,
		Channels:      probe.Channels,
		NeedsChunking: needsChunking,
		ChunkCount:    chunkCount,
		ChunkStrategy: chunkStrategy,
	}
}

// ChunkPlanCount mirrors Python's calculation of how many chunks will be
// produced for a recording of `totalMS` milliseconds.
func ChunkPlanCount(totalMS, durationMS, overlapMS int) int {
	if totalMS <= 0 || durationMS <= 0 || overlapMS < 0 || overlapMS >= durationMS {
		return 0
	}
	if totalMS <= durationMS {
		return 1
	}
	step := durationMS - overlapMS
	remaining := totalMS - durationMS
	return 1 + (remaining+step-1)/step
}
